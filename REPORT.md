# Threads exercises report
Thaís Steinmuller, RA: 224707

## System specification

```
OS: Fedora Linux 41 (Workstation Edition) x86_64
Kernel: Linux 6.12.15
CPU: 13th Gen Intel(R) Core(TM) i7-1355U (12) @ 5.00 GHz
C Compiler: GNU 14.2.1
```

Here is the result of the `lscpu` command:
```
Architecture:             x86_64
  CPU op-mode(s):         32-bit, 64-bit
  Address sizes:          39 bits physical, 48 bits virtual
  Byte Order:             Little Endian
CPU(s):                   12
  On-line CPU(s) list:    0-11
Vendor ID:                GenuineIntel
  Model name:             13th Gen Intel(R) Core(TM) i7-1355U
    CPU family:           6
    Model:                186
    Thread(s) per core:   2
```

## Exercise 1: Matrix Multiplication

For a first implementation, let's parallelize the main loop of the matrix multiplication using:
```c
#pragma omp parallel for private(sum)
for (int i = 0; i < size; ++i) {
    ...
```

And measure the speedup obtained:
```
Test 1: Median Speedup = 0.01x
Test 2: Median Speedup = 1.94x
Test 3: Median Speedup = 2.35x
Test 4: Median Speedup = 2.61x
Test 5: Median Speedup = 2.11x
```

When the variable status (private, shared) is not specified, variable declared prior to a parallel region are shared between the threads while variables declared inside a parallel region are private to each thread.

By default the scheduling is static which fits our use case because each loop contains the same amount of work.
We can try to use the `collapse` close to create even more task by parallelizing the first and the second loop.
This will create more tasks to be scheduled and could help to keep the threads busy

```c
#pragma omp parallel for private(sum) collapse(2)
for (int i = 0; i < size; ++i) {
    ...
```

Let's measure the speedup again:
```
Test 1: Median Speedup = 0.01x
Test 2: Median Speedup = 1.92x
Test 3: Median Speedup = 2.43x
Test 4: Median Speedup = 2.53x
Test 5: Median Speedup = 2.27x
```

This did not change a lot, either way the each task doing the same amount of work already allow the compiler to keep the threads busy.

One thing which is crucial while iterating over large arrays are cache misses.
To get a good speedup we want to minimize them by improving memory reads and write locality.

We can use perf to measure the cache misses of our program:
```sh
taskset -c 0-3 perf stat --cputype core -r 20 -e cache-misses -- ./build/parallel tests/4.in > /dev/null
```
```
Performance counter stats for './build/parallel tests/4.in' (20 runs):
    15 204 879      cpu_core/cache-misses/u  ( +-  8,84% )
    1,8164 +- 0,0369 seconds time elapsed  ( +-  2,03% )
```

The inner loop increments the variable k to iterate over the matrices.
The element of matrix `a` are iterated consecutively: `i * size + 1`, `i * size + 2`, ...
But the element of matrix are not: `1 * size + j`, `2 * size + j`, etc...
```c
sum = sum + a[i * size + k] * b[k * size + j];
```

We could avoid this by transposing the matrix `b` during initialization:

```c
// Initialize matrices
void initialize_matrices(float *a, float *b, float *c, unsigned size,
                         unsigned seed) {
    ...
      b[j * size + i] = rand() % 10;
    ...
  }
}

void multiply(float *a, float *b, float *c, unsigned size) {
    ...
        sum = sum + a[i * size + k] * b[j * size + k];
    ...
}
```

Let's measure again the cache misses with this implementation:
```
Performance counter stats for './build/parallel tests/4.in' (20 runs):
    4 079 222      cpu_core/cache-misses/u ( +- 12,49% )
    0,59013 +- 0,00199 seconds time elapsed ( +-  0,34% )
```
And... we divided them by almost 4 with this trick!
We can measure the speedup again:
```
Test 1: Median Speedup = 0.01x
Test 2: Median Speedup = 2.05x
Test 3: Median Speedup = 2.80x
Test 4: Median Speedup = 4.57x
Test 5: Median Speedup = 4.27x
```

This is much better :)

## Exercise 2: Prime

We want to parallelize the main loop of the `prime_default` function using openmp.
However each loop iteration write to a shared variable `total` which may cause a race condition.
Luckily openmp allows us to declare that a variable is a reduction with the `reduction` clause indicating the binary operator to use for reduction:
```c
#pragma omp parallel for private(j,prime) reduction(+:total)
for (i = 2; i <= n; i++) {
    ...
```

We can measure a first speedup with this implementation:
```
Test 1: Median Speedup = 1.94x
Test 2: Median Speedup = 2.19x
Test 3: Median Speedup = 2.16x
Test 4: Median Speedup = 2.26x
Test 5: Median Speedup = 2.19x
```

This implementation uses a sieve of Eratosthenes to determine if n is prime.
The complexity of the algorithm is O(n) which indicates that the workload of
a loop iteration testing is n is prime will be proportional to n.

We did not specified a scheduling policy which means that the policy will be `schedule(static,nb-iteration/nb-threads)`:
iterations will be divided in chunks of similar size and each thread will receive at most one chunk.

As the tasks complexity vary widely this may not be the smartest policy for our case as some chunks may be way greater than others.
The openmp scheduling policies are:
- static: each thread receive the same number of chunks
- dynamic: a thread will receive a new chunk as soon as it terminated the previous one
- guided: similar to dynamic but the chunk size will be (nb-unassigned-iterations/nb-threads) which means the chunk size will decrease until the chunk size prescribed in the schedule clause.
- auto: The scheduling policy is determined automatically at compile time or runtime
- runtime: The scheduling policy is determined automatically at runtime

Let's try the `dynamic` policy:
```c
#pragma omp parallel for private(j,prime) reduction(+:total) schedule(dynamic)
```
```
Test 1: Median Speedup = 2.84x
Test 2: Median Speedup = 3.05x
Test 3: Median Speedup = 2.99x
Test 4: Median Speedup = 3.00x
Test 5: Median Speedup = 3.00x
```

And the `guided` policy:
```c
#pragma omp parallel for private(j,prime) reduction(+:total) schedule(guided)
```
```
Test 1: Median Speedup = 2.78x
Test 2: Median Speedup = 2.98x
Test 3: Median Speedup = 2.95x
Test 4: Median Speedup = 2.99x
Test 5: Median Speedup = 2.92x
```

The `dynamic` policy has a slightly better performance which could be account for the greater overhead of the `guided` scheduling.

Until now we improved the speedup by improving the parallelization of the computation
but we can also improve the complexity of our sieve by only looking for divisor of `n` smaller than `sqrt(n)`:
if `i > sqrt(n)` divides `n` then there exists `j < sqrt(n)` dividing `n` with `i * j = n`.

```c
for (j = 2; j * j <= i; j++) {
    if (i % j == 0) {
        prime = 0;
        break;
    }
}
```

```
Test 1: Median Speedup = 40.80x
Test 2: Median Speedup = 84.51x
Test 3: Median Speedup = 157.76x
Test 4: Median Speedup = 311.12x
Test 5: Median Speedup = 579.00x
```

This is the consequence of a general rule: always improve the algorithm first and then it's efficiency.
