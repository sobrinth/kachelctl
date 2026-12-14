# reasoning

**Prompt:** How many times does the digit 7 appear when writing all integers from 1 to 1000?

**Verdict:** pass 

**Thinking tokens:** 82 words, 606 output tokens @ 83.2 tok/s

## Answer

## Setting Up the Count

I'll count how many times the digit **7** appears in each place value, from 1 to 1000. (Note: 1000 contains no 7s, so it contributes nothing.)

### Units place
Numbers with 7 in the ones place: 7, 17, 27, …, 997

These increase by 10, giving $\dfrac{997-7}{10}+1 = 100$ numbers → **100 sevens**

### Tens place
Numbers with 7 in the tens place: 70–79, 170–179, 270–279, …, 970–979

That's 10 blocks of 10 consecutive numbers → $10 \times 10 = 100$ numbers → **100 sevens**

### Hundreds place
Numbers with 7 in the hundreds place: 700–799

That's **100 numbers** → **100 sevens**

### Total

$$100 + 100 + 100 = \boxed{300}$$

**Quick check with a slicker method:** Write every number from 000 to 999 as a 3-digit string. There are 1000 such strings and 3000 digit slots total; by symmetry each digit 0–9 fills a slot equally often, so each appears $\frac{3000}{10} = 300$ times. Since adding 1000 adds no sevens, the answer is **300**.

*Note: this counts occurrences, not numbers — e.g., 777 is counted three times.*

<details><summary>Thinking</summary>

We need to count occurrences of digit 7 in numbers 1 to 1000.

Standard approach: count from 000 to 999 (3-digit strings), each digit position has 7 appearing 100 times, so 3 × 100 = 300. Adding 1000 adds no 7s.

So 300.

Let me verify: units digit: 7,17,...,997 → 100 numbers. Tens digit: numbers where tens digit is 7: 70-79, 170-179, ..., 970-979 → 10 × 10 = 100. Hundreds digit: 700-799 → 100. Total 300.

1000 contributes 0. Answer: 300.

</details>
