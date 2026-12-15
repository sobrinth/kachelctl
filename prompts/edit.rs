//! Minimal GGUF header reader: metadata key/values only, never tensor data.
//!
//! Format: <https://github.com/ggml-org/ggml/blob/master/docs/gguf.md>. Versions 2 and 3 are supported
//! (both use 64-bit lengths). Arrays are skipped and only their length and element type are kept, so
//! reading a header with a 150k-entry vocabulary stays cheap.

use std::fs::File;
use std::io::{self, BufReader, Read};
use std::path::{Path, PathBuf};

const MAGIC: &[u8; 4] = b"GGUF";
/// Upper bound for a single string (chat templates are the largest, a few hundred KiB).
const MAX_STRING: u64 = 64 * 1024 * 1024;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("{path}: not a GGUF file")]
    NotGguf { path: PathBuf },
    #[error("{path}: unsupported GGUF version {version}")]
    Version { path: PathBuf, version: u32 },
    #[error("{path}: malformed metadata: {reason}")]
    Malformed { path: PathBuf, reason: String },
}

pub type Result<T> = std::result::Result<T, Error>;

/// A metadata value. Arrays are not materialised.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Uint(u64),
    Int(i64),
    Float(f64),
    Bool(bool),
    String(String),
    Array { elem_type: u32, len: u64 },
}

impl Value {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s),
            _ => None,
        }
    }
}

/// Iterates the metadata key/value pairs of a GGUF file.
pub struct Reader<R> {
    inner: R,
    path: PathBuf,
    remaining: u64,
}

impl Reader<BufReader<File>> {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).map_err(|source| Error::Io {
            path: path.to_owned(),
            source,
        })?;
        Reader::new(BufReader::new(file), path)
    }
}

impl<R: Read> Reader<R> {
    pub fn new(mut inner: R, path: &Path) -> Result<Self> {
        let path = path.to_owned();
        let mut magic = [0u8; 4];
        read_exact(&mut inner, &mut magic, &path)?;
        if &magic != MAGIC {
            return Err(Error::NotGguf { path });
        }
        let version = u32::from_le_bytes(read_array(&mut inner, &path)?);
        if !(2..=3).contains(&version) {
            return Err(Error::Version { path, version });
        }
        let _tensor_count = u64::from_le_bytes(read_array(&mut inner, &path)?);
        let kv_count = u64::from_le_bytes(read_array(&mut inner, &path)?);
        Ok(Reader {
            inner,
            path,
            remaining: kv_count,
        })
    }

    /// The next key/value pair, or `None` after the last one.
    pub fn next_kv(&mut self) -> Result<Option<(String, Value)>> {
        if self.remaining == 0 {
            return Ok(None);
        }
        self.remaining -= 1;
        let key = self.string()?;
        let ty = self.u32()?;
        let value = self.value(ty)?;
        Ok(Some((key, value)))
    }

    /// Finds one key, reading only as far as needed.
    pub fn find(&mut self, key: &str) -> Result<Option<Value>> {
        while let Some((k, v)) = self.next_kv()? {
            if k == key {
                return Ok(Some(v));
            }
        }
        Ok(None)
    }

    fn value(&mut self, ty: u32) -> Result<Value> {
        Ok(match ty {
            0 => Value::Uint(u8::from_le_bytes(self.array()?).into()),
            1 => Value::Int(i8::from_le_bytes(self.array()?).into()),
            2 => Value::Uint(u16::from_le_bytes(self.array()?).into()),
            3 => Value::Int(i16::from_le_bytes(self.array()?).into()),
            4 => Value::Uint(self.u32()?.into()),
            5 => Value::Int(i32::from_le_bytes(self.array()?).into()),
            6 => Value::Float(f32::from_le_bytes(self.array()?).into()),
            7 => Value::Bool(u8::from_le_bytes(self.array()?) != 0),
            8 => Value::String(self.string()?),
            9 => {
                let elem_type = self.u32()?;
                let len = self.u64()?;
                for _ in 0..len {
                    self.skip(elem_type)?;
                }
                Value::Array { elem_type, len }
            }
            10 => Value::Uint(self.u64()?),
            11 => Value::Int(i64::from_le_bytes(self.array()?)),
            12 => Value::Float(f64::from_le_bytes(self.array()?)),
            other => return Err(self.malformed(format!("unknown value type {other}"))),
        })
    }

    fn skip(&mut self, ty: u32) -> Result<()> {
        let size: u64 = match ty {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            8 => self.u64()?,
            9 => return Err(self.malformed("nested arrays are not supported".into())),
            other => return Err(self.malformed(format!("unknown array element type {other}"))),
        };
        let copied =
            io::copy(&mut (&mut self.inner).take(size), &mut io::sink()).map_err(|source| Error::Io {
                path: self.path.clone(),
                source,
            })?;
        if copied != size {
            return Err(self.malformed("unexpected end of file".into()));
        }
        Ok(())
    }

    fn string(&mut self) -> Result<String> {
        let len = self.u64()?;
        if len > MAX_STRING {
            return Err(self.malformed(format!("string of {len} bytes")));
        }
        let mut buf = vec![0u8; len as usize];
        read_exact(&mut self.inner, &mut buf, &self.path)?;
        String::from_utf8(buf).map_err(|_| self.malformed("string is not UTF-8".into()))
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        read_array(&mut self.inner, &self.path)
    }

    fn malformed(&self, reason: String) -> Error {
        Error::Malformed {
            path: self.path.clone(),
            reason,
        }
    }
}

/// `general.architecture` of a GGUF file (e.g. `qwen4exp`, `llama`).
pub fn architecture(path: &Path) -> Result<String> {
    match Reader::open(path)?.find("general.architecture")? {
        Some(Value::String(arch)) => Ok(arch),
        Some(_) => Err(Error::Malformed {
            path: path.to_owned(),
            reason: "general.architecture is not a string".into(),
        }),
        None => Err(Error::Malformed {
            path: path.to_owned(),
            reason: "no general.architecture".into(),
        }),
    }
}

fn read_exact(r: &mut impl Read, buf: &mut [u8], path: &Path) -> Result<()> {
    r.read_exact(buf).map_err(|source| match source.kind() {
        io::ErrorKind::UnexpectedEof => Error::Malformed {
            path: path.to_owned(),
            reason: "unexpected end of file".into(),
        },
        _ => Error::Io {
            path: path.to_owned(),
            source,
        },
    })
}

fn read_array<const N: usize>(r: &mut impl Read, path: &Path) -> Result<[u8; N]> {
    let mut buf = [0u8; N];
    read_exact(r, &mut buf, path)?;
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn string(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    }

    fn header(kvs: u64) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend(MAGIC);
        out.extend(3u32.to_le_bytes());
        out.extend(0u64.to_le_bytes());
        out.extend(kvs.to_le_bytes());
        out
    }

    #[test]
    fn reads_scalars_and_skips_arrays() -> Result<()> {
        let mut data = header(3);
        // tokenizer.ggml.tokens: array of 2 strings
        string(&mut data, "tokenizer.ggml.tokens");
        data.extend(9u32.to_le_bytes());
        data.extend(8u32.to_le_bytes());
        data.extend(2u64.to_le_bytes());
        string(&mut data, "a");
        string(&mut data, "bc");
        // qwen4exp.block_count: u32
        string(&mut data, "qwen4exp.block_count");
        data.extend(4u32.to_le_bytes());
        data.extend(40u32.to_le_bytes());
        // general.architecture: string
        string(&mut data, "general.architecture");
        data.extend(8u32.to_le_bytes());
        string(&mut data, "qwen4exp");

        let mut reader = Reader::new(data.as_slice(), Path::new("test.gguf"))?;
        assert_eq!(
            reader.next_kv()?,
            Some((
                "tokenizer.ggml.tokens".into(),
                Value::Array { elem_type: 8, len: 2 }
            ))
        );
        assert_eq!(
            reader.next_kv()?,
            Some(("qwen4exp.block_count".into(), Value::Uint(40)))
        );
        assert_eq!(
            reader.find("general.architecture")?,
            Some(Value::String("qwen4exp".into()))
        );
        assert_eq!(reader.next_kv()?, None);
        Ok(())
    }

    #[test]
    fn rejects_non_gguf() {
        let data = b"GGML\x03\x00\x00\x00";
        assert!(matches!(
            Reader::new(&data[..], Path::new("x")),
            Err(Error::NotGguf { .. })
        ));
    }

    #[test]
    fn truncated_is_malformed() {
        let mut data = header(1);
        string(&mut data, "general.architecture");
        assert!(matches!(
            Reader::new(data.as_slice(), Path::new("x")).and_then(|mut r| r.next_kv()),
            Err(Error::Malformed { .. })
        ));
    }
}
