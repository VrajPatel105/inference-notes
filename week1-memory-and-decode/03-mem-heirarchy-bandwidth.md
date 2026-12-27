# GPU Memory Heirarchies and Bandwidths

heirarchy of gpu mem : 
1. registers (private to one thread) 
2. shared memory and L1 (on-chip memory inside each processor block) 
3. L2 (an on-chip cache shared by the whole GPU) 
4. DRAM (the off-chip memory chips, my laptop has GDDR7 , HBM on datacenter parts).


Each of the above levels have two numbers: latency and bandwidth

## Latency and Bandwidth

Latency : Latency is how long one request takes to come back, it's measured in clock cycles (one tick of gpu clock, is about half a nanosecond at 2GHz).

Bandwidth: Bandwidth is how many bytes per second the level delivers when many requests are in flight. One GB/s means 10^9 bytes per second. 


## How these things work (see extra-code/pc_stats.txt for my gpu's stats)

1. latency and bandwidth are lined bty Little's law: bytes in flight = bandwidth x latency.

2. registers: registers are the fastest storage. Each SM has 65536 32-bit registers (256KB), and one thread can use at max 255 registers.
              If each thread on sm uses more registers, fewer warps can fit/issued. for compute capability of 12.0, which is my sm_120, it allows at most 48 resident warps per SM. 
              If a kernel needs more registers that it gets, then the values spill to local memory, which despite it's name lives in DRAM and is cached in L1 and L2.

3. Shared Memory and L1: On compute capability 12.0, each SM has 128 KB of on-chip SRAM and same physical mem is spilt between shared mem and L1. 
                         One block can use up to 99KB, CUDA reserves 1KB per block, and anytihng over 48 KB needs a dynamic opt-in. L1 is the hardware managed cache. on average, both takes about 30 to 40 cycles of latency. 
                         Shared memory has 32 banks, each 4 bytes wide, so a warp can access up to 128 bytes per cycle. When two lanes hit different addresses in the same bank, they are serialized, thiis is also refered to as bank conflict.

4. L2 cache: L2 is on chip and shared by all SMs and every DRAM read and write passes through it. For my laptop, it holds 50331648 bytes which is about 48 Mb. A microbenchmark mesaured the latency of this chips family, and it's about 358 cycles. L2 bandwidth is well above DRAM bandwidth.

5. DRAM: My gpu has 16GB GDDR7 and measured bandwidth is 779 GB/s. This microbenchmark tested this to be having a latency of about 877 cycles. (i will include the measurements for my gpu below). 

6. Coalescing: When the 32 lanes of a warp issue a load, the hardware merges their addresses into as few 32-byte pieces as possible. These pieces are called sectors. If 32 lanes read 32 consecutive 4-byte words, that is 128 bytes in four sectors, and every byte is used. If the lanes are far apart, each lane needs its own sector, so 32 sectors (1,024 bytes) move to deliver 128 useful bytes, which is 12.5% efficiency. The fixes: give adjacent lanes adjacent addresses, use 16-byte vector loads, and stage oddly shaped data through shared memory.


## Measured latency: RTX 5080 Laptop GPU

| Level | Cycles |
|---|---|
| Register (dependent FMA) | 6 |
| Shared memory | 34 |
| L1 | 44 |
| L2 | 341 |
| DRAM | ~950 |


## Worked example

### Decode at batch size 1 through the Llama-3-8B FFN up projection: a 4096 x 14336 weight matrix times a 4096-element FP16 activation vector. Compare FP16 weights with 4-bit weights that have one FP16 scale per group of 128 input weights. Bandwidth is 779 GB/s.

1. Run cudaGetDeviceProperties and write down multiProcessorCount and clockRate.
    - I got 60 SM x 128 cuda cores = 7680 cores
    - clockRate = 1500 MHz (1.5 GHz)

2. Convert the about DRAM latency to nanoseconds: cycles / clock in GHz.
    - DRAM for my gpu is 950 cycles 
    - 950 / 1.5 = 633 nanoseconds

3. Multiply 779 GB/s by that latency to get the bytes that must be in flight across the whole GPU.
    - 779 gb/s x 633 ns = 779 x 10^9 bytes x 633 x 10^-9 = 493000 bytes == 493 KB

4. Divide by your SM count to get bytes in flight per SM.
    - 493 KB / 60 = 8.2 kb (8200 bytes)

5. Divide by 512 bytes (one warp of 16-byte loads) to get how many warp loads each SM must keep outstanding.
    - 8200 bytes / 512 bytes = 16 warp loads per SM


