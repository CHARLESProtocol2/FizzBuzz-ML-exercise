# FizzBuzz: For numbers 1 to N:
#   - divisible by 3 → "fizz"
#   - divisible by 5 → "buzz"
#   - divisible by both → "fizzbuzz"
#   - otherwise → the number as a string

def fizzbuzz(number):
    fizz = (number % 3) == 0
    buzz = (number % 5) == 0
    if fizz and buzz:
        return 'fizzbuzz'
    elif fizz:
        return 'fizz'
    elif buzz:
        return 'buzz'
    else:
        return str(number)

# Data generation
import random
import pandas as pd

numbers = random.sample(range(1, 1_000_000), 200_000)
examples = pd.DataFrame(
    [(n, fizzbuzz(n)) for n in numbers],
    columns=['n', 'fizzbuzz']
)