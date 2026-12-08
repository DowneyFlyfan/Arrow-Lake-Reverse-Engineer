# Arrow Lake Architecture

## Overall

![](./imgs/Lion_Cove_Arch.png)

## $\mu$ ops

- 192 entry

## Cache

> Data/Instruction Cache

![](./imgs/Cache.png)

![](./imgs/Data_Cache_Detail.png)

| Cache Level | Size | Ways | Load-To-Use | Read BW |
|-------------|------|------|-------------|---------|
| L0 D-Cache | 48KB | 12 | 4 | 3x256b / 2x512b |
| L1 D-Cache | 192KB | 12 | 9 | 2x64B |
| L1 I-Cache | 64KB | 12 | | |
| L2 for each P-Core | 3MB | 10 | 17 | 2x64B |
| L2 for every 4 E-Cores | 4MB | 10 | | |
| Shared L3 | 30MB | 12 | | |

> BTB

- A possible BTB Structure

![](./imgs/BTB_Structure.png)

| Buffer Level | Redwood Cove | Lion Cove |
|--------------|--------------|-----------|
| L0 BTB | 128 | 256 |
| L1 BTB | 5K | 6K |
| L2 BTB | 12K | 12K |

## CPU

| Core Type | Core Count | Core IDs | Architecture | Base Frequency | Notes |
|-----------|------------|----------|--------------|----------------|-------|
| E-Core | 12 | 8-19 | SkyMont | 4.6GHz | |
| P-Core | 8 | 0-7 | Lion-Cove | 5.4GHz | Core 0 and 4 are **favored cores** with MaxFreq 5.5GHz |

## X86 Instructions

| Jump Type | Instruction | Description | Length |
|-----------|-------------|-------------|--------|
| Direct Jump | `jmp target` | Direct jump to target address | 5 Bytes |
| Quick Indirect Jump | `jmp r10` | Indirect jump using register | 3 Bytes |
| Slow Indirect Jump | `jmp [r10]` | Indirect jump fetching target from memory | 2 Bytes |

## Others

- Arrow Lake doesn't support **SMT**, so we don't have to consider SMT related code or section in paper

- OOO Engine

![](./imgs/OOO_Engine.png)

- Integar Execution

![](./imgs/Integar_Execution.png)

# TODO

> We start with Lion Cove (P-cores): CoreID (0-7)

## L2-BTB(Branch Target Buffer in L2 Cache)

- Address Type

- BTB Bits for tags

- Associativity

### BTB Bits for indexes

> In general, index could be hased by different slices of `PC[21:0]` that have the same length, or simply, slice of `PC[21:0]`.

## PHR(Path History Register)

- Length

- Update Policy

## IBP(Indirect Branch Predictor)

- PC Bits for Index/Tag:

# Conclusion

## L2-BTB(Branch Target Buffer in L2 Cache)

- PC Bits for index/tag: `PC[21:0]`, Results **from** `./Yufan/BTB_IBP_PC_Bits/fig_pc_inputs.pdf`

- Capacity: 12K Bytes, Results **from Intel offical PPT**

- Lion Cove in Arrow Lake and Lunar Lake are a bit different
