# reasoning

**Prompt:** How many times does the digit 7 appear when writing all integers from 1 to 1000?

**Verdict:** pass 

**Thinking tokens:** 95 words, 568 output tokens @ 80.7 tok/s

## Answer

## Setting Up the Count

I'll count how many times 7 appears in each digit position separately, for the numbers 1 through 1000 (the number 1000 contains no 7, so it adds nothing).

**Units place = 7**

These are 7, 17, 27, …, 997.
$$\frac{997-7}{10}+1 = 100 \text{ numbers}$$

**Tens place = 7**

These are the blocks 70–79, 170–179, …, 970–979. That's 10 blocks of 10 numbers:
$$10 \times 10 = 100 \text{ numbers}$$

**Hundreds place = 7**

These are 700–799:
$$100 \text{ numbers}$$

## Total

$$100 + 100 + 100 = \boxed{300}$$

## Quick Sanity Check

Think of every number from 000 to 999 written with three digits (leading zeros don't affect the count of 7s). That's $1000 \times 3 = 3000$ digit positions, and by symmetry each digit 0–9 appears equally often:
$$\frac{3000}{10} = 300$$

Note that numbers like 777 get counted three times — correctly so, since the digit 7 genuinely appears three times there.

<details><summary>Thinking</summary>

We need to count occurrences of digit 7 in numbers 1 to 1000.

Standard approach: consider numbers 000 to 999 (three digits, with leading zeros). That's 1000 numbers × 3 digit positions = 3000 digit slots, each digit 0-9 equally likely: 300 occurrences of each digit. So digit 7 appears 300 times among 0–999. Adding 1000 contributes no 7s.

Answer: 300.

Let me verify with per-position count: units digit 7: numbers 7,17,...,997 → 100 numbers. Tens digit 7: x70–x79 for x=0..9 → 10 × 10 = 100. Hundreds digit 7: 700–799 → 100. Total 300.

</details>
