//! kachelctl: configure, start and supervise llama.cpp for this workstation.

mod apply;
mod ask;
mod background;
mod bench;
mod build;
mod check;
mod client;
mod complete;
mod doctor;
mod gpu;
mod history;
mod inspect;
mod launch;
mod list;
mod machine;
mod prompts;
mod proxy;
mod pull;
mod quality;
mod release;
mod run;
mod serve;
mod server;
mod sleep;
mod slot;
mod stats;
mod status;
mod style;
mod supervise;
mod verified;

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{CommandFactory, Parser, Subcommand};
use config::{Config, Model};
use tracing_subscriber::EnvFilter;

#[derive(Debug, Parser)]
#[command(
    version = env!("KACHELCTL_VERSION"),
    about = "Configure, start and supervise llama.cpp",
    styles = style::clap_styles()
)]
struct Cli {
    /// Directory with harness.toml and models.toml [default: nearest one from the cwd up, else ~/.config/kachelctl]
    #[arg(long, global = true, env = "KACHEL_CONFIG_DIR", value_name = "DIR")]
    config_dir: Option<PathBuf>,
    /// Machine-readable output on stdout
    #[arg(long, global = true)]
    json: bool,
    /// Colours and emoji in human output [env: NO_COLOR turns them off]
    #[arg(long, global = true, value_name = "WHEN", default_value = "auto")]
    color: style::ColorChoice,
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// List the models in models.toml
    List,
    /// Validate harness.toml and models.toml against the llama.cpp build
    Check,
    /// Check the toolchain, driver, GPU and builds
    Doctor,
    /// Build llama.cpp at the locked commit, or move the pin (--update, --ref, --pr)
    Build(build::BuildArgs),
    /// Print the bin directory of a build (for scripts: LLAMA_BIN="$(kachelctl bin)")
    Bin {
        /// Build name from harness.toml [builds]
        #[arg(long, default_value = "stable", add = complete::builds())]
        build: String,
    },
    /// Start llama-server with a model and supervise it (foreground, systemd-ready)
    Serve(serve::ServeArgs),
    /// Like serve, but in the background (systemd user unit); returns once the model is loaded
    Start(serve::ServeArgs),
    /// Stop the background server
    Stop,
    /// Put the model to sleep now: free the VRAM without waiting for the idle timer
    Sleep,
    /// Restart the background server with the current config (same model unless one is given)
    Restart(serve::ServeArgs),
    /// Log of the background server (journald)
    Logs {
        /// Keep printing new lines
        #[arg(short, long)]
        follow: bool,
        /// Lines to show
        #[arg(short = 'n', long, default_value_t = 50)]
        lines: u32,
    },
    /// Chat with a model in the terminal (llama-cli, same config as serve)
    Run(run::RunArgs),
    /// Is the server up, what does it serve, how fast has it been, VRAM
    Status,
    /// How much the server has served: this session and all-time totals across restarts
    Stats,
    /// Send one prompt to the running server (streamed: thinking, answer, speed)
    Ask(ask::AskArgs),
    /// Measure speed on a real server (history in bench/<model>.jsonl), sweep args, --apply the winner
    Bench(bench::BenchArgs),
    /// Check model output: KL divergence vs reference logits (llama-perplexity) and the prompt suite
    Quality(quality::QualityArgs),
    /// Save / restore the server's processed context to disk (survives restarts)
    #[command(subcommand)]
    Slot(slot::SlotCommand),
    /// Download a model's files, verify their sha256 and pin them in kachel.lock
    Pull(pull::PullArgs),
    /// Show GGUF metadata of a model or file, next to the configured values
    Inspect(inspect::InspectArgs),
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Config(#[from] config::Error),
    #[error(transparent)]
    Backend(#[from] backend::Error),
    #[error(transparent)]
    Gguf(#[from] gguf::Error),
    #[error(transparent)]
    Hub(#[from] hub::Error),
    #[error("{context}: {source}")]
    Io {
        context: String,
        #[source]
        source: std::io::Error,
    },
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error("{url}: {source}")]
    Http {
        url: String,
        #[source]
        source: reqwest::Error,
    },
    #[error("{0}")]
    Refused(String),
}

pub type Result<T> = std::result::Result<T, Error>;

fn main() -> ExitCode {
    // `kachelctl status | head`: end quietly on a closed pipe like other CLI tools, instead of panicking in
    // println!. SAFETY: called first in main, before any thread exists; SIG_DFL installs no handler code.
    let _ = unsafe {
        nix::sys::signal::signal(
            nix::sys::signal::Signal::SIGPIPE,
            nix::sys::signal::SigHandler::SigDfl,
        )
    };
    // `COMPLETE=fish kachelctl | source`: completion requests are answered here and exit.
    clap_complete::CompleteEnv::with_factory(Cli::command).complete();
    let cli = Cli::parse();
    style::init(cli.color, cli.json);
    let filter = || EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    // `serve` keeps tracing's default lines with timestamps even on a terminal: they end up in the
    // journal under `start`, and `kachelctl logs` parses that shape.
    let serving = matches!(cli.command, Command::Serve(_));
    if style::err() && !serving {
        tracing_subscriber::fmt()
            .with_env_filter(filter())
            .with_writer(std::io::stderr)
            .event_format(style::Pretty)
            .init();
    } else {
        tracing_subscriber::fmt()
            .with_env_filter(filter())
            .with_writer(std::io::stderr)
            .with_ansi(style::err())
            .with_target(false)
            .init();
    }
    match run(cli) {
        Ok(code) => code,
        Err(err) => {
            let mut message = err.to_string();
            let mut source = std::error::Error::source(&err);
            while let Some(cause) = source {
                // thiserror's `{source}` formatting often already contains the cause.
                let cause_text = cause.to_string();
                if !message.contains(&cause_text) {
                    message.push_str(&format!(": {cause_text}"));
                }
                source = cause.source();
            }
            tracing::error!("{message}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<ExitCode> {
    let cwd = std::env::current_dir().map_err(|source| Error::Io {
        context: "current directory".into(),
        source,
    })?;
    let cfg = Config::discover(cli.config_dir.as_deref(), &cwd)?;
    match cli.command {
        Command::List => list::list(&cfg, cli.json),
        Command::Check => check::check(&cfg, cli.json),
        Command::Doctor => doctor::doctor(&cfg, cli.json),
        Command::Build(args) => build::build(&cfg, args),
        Command::Bin { build } => {
            let bin = cfg.build_location(&build)?.bin();
            backend::LlamaCpp::new(&bin).require(backend::Tool::Server)?;
            println!("{}", bin.display());
            Ok(ExitCode::SUCCESS)
        }
        Command::Serve(args) => runtime()?.block_on(serve::serve(&cfg, args, cli.json)),
        Command::Start(args) if args.dry_run => runtime()?.block_on(serve::serve(&cfg, args, cli.json)),
        Command::Start(args) => runtime()?.block_on(background::start(&cfg, args)),
        Command::Stop => background::stop(),
        Command::Sleep => runtime()?.block_on(sleep::sleep(&cfg, cli.json)),
        Command::Restart(args) => runtime()?.block_on(background::restart(&cfg, args)),
        Command::Logs { follow, lines } => background::logs(follow, lines),
        Command::Run(args) => run::run(&cfg, args, cli.json),
        Command::Bench(args) => runtime()?.block_on(bench::bench(&cfg, args, cli.json)),
        Command::Quality(args) => runtime()?.block_on(quality::quality(&cfg, args, cli.json)),
        Command::Slot(command) => runtime()?.block_on(slot::slot(&cfg, command, cli.json)),
        Command::Status => runtime()?.block_on(status::status(&cfg, cli.json)),
        Command::Stats => runtime()?.block_on(stats::stats(&cfg, cli.json)),
        Command::Ask(args) => runtime()?.block_on(ask::ask(&cfg, args, cli.json)),
        Command::Pull(args) => runtime()?.block_on(pull::pull(&cfg, args)),
        Command::Inspect(args) => inspect::inspect(&cfg, args, cli.json),
    }
}

fn runtime() -> Result<tokio::runtime::Runtime> {
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|source| Error::Io {
            context: "starting the tokio runtime".into(),
            source,
        })
}

/// The model's family: set in the registry, or `general.architecture` of its first file.
pub fn family(model: &Model) -> Result<String> {
    if let Some(family) = &model.family {
        return Ok(family.clone());
    }
    let first = model.files.first().ok_or_else(|| config::Error::NoFiles {
        model: model.id.clone(),
    })?;
    Ok(gguf::architecture(first)?)
}

/// A command line as one shell-pasteable string.
pub fn shell_line(program: &std::path::Path, argv: &[String]) -> String {
    std::iter::once(program.to_string_lossy().into_owned())
        .chain(argv.iter().cloned())
        .map(|arg| shell_quote(&arg))
        .collect::<Vec<_>>()
        .join(" ")
}

fn shell_quote(arg: &str) -> String {
    let plain = !arg.is_empty()
        && arg
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "-_./:=,+@%".contains(c));
    if plain {
        arg.to_owned()
    } else {
        format!("'{}'", arg.replace('\'', r"'\''"))
    }
}
