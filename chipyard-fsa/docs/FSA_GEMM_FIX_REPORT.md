# FSA Standalone GEMM — Báo cáo sửa lỗi

**Ngày:** 2026-10-29  
**Repo:** `/data/namcv10/chipyard-fsa`  
**Config:** `AXI4FSA32X32Int8Config` (SA 32×32, INT8×INT8 → INT32)  
**Mục tiêu:** chạy `python main.py --gemm` và nhận output đúng, kỳ vọng toàn bộ phần tử bằng `1` (dùng `A = ones`, `B = identity`).

---

## 1. Kết quả cuối cùng

```
================== GEMM ALL-ONES TEST RESULT ==================
Output shape: (32, 32)
[[1 1 1 ... 1 1 1]
 [1 1 1 ... 1 1 1]
 ...
 [1 1 1 ... 1 1 1]]
Expected (all 1):
[[1 1 1 ... 1 1 1]
 [1 1 1 ... 1 1 1]
 ...
 [1 1 1 ... 1 1 1]]
Match: True
```

- `Match: True`
- 1024/1024 phần tử đúng (trước khi sửa chỉ có 42/1024).
- Sim kết thúc sau 4347 cycles (trước khi sửa: 3627 cycles nhưng store mới chạy được một phần).

---

## 2. Tổng hợp các file đã sửa

| # | File | Loại | Nội dung |
|---|------|------|----------|
| 1 | `generators/fsa/src/main/scala/fsa/ExecutionPlan.scala` | Scala/RTL | Khôi phục `package fsa`; bỏ cộng địa chỉ lần hai trong `SpReadDesc`/`AccReadDesc` |
| 2 | `generators/fsa/python/main.py` | Python | Khôi phục file bị cắt; thêm kernel `standalone_gemm` + `--gemm`; test `ones @ identity` |
| 3 | `generators/fsa/src/main/scala/fsa/AXI4FSA.scala` | Scala/RTL | Sửa race của `fence(stop=True)`; sửa typo `dma` → `matrix` |
| 4 | `generators/fsa/src/main/scala/fsa/dma/LSQ.scala` | Scala/RTL | Tự dequeue entry DMA không có semaphore release (`sem=None`) |

---

## 3. Chi tiết từng lỗi

### Lỗi 1 — Scala không compile: `package` bị comment

**File:** `generators/fsa/src/main/scala/fsa/ExecutionPlan.scala:1`

**Triệu chứng:** `sbt fsa/compile` fail vì toàn bộ file không thuộc package `fsa`.

**Trước:**
```scala
// package fsa
```

**Sau:**
```scala
package fsa
```

---

### Lỗi 2 — `main.py` bị cắt giữa file

**File:** `generators/fsa/python/main.py`

**Triệu chứng:** file kết thúc giữa lệnh `print(` (~dòng 195), thiếu block `if __name__ == "__main__"`, không chạy được.

**Cách sửa:**
- Đóng lệnh `print` còn dang dở.
- Thêm nhánh `run_gemm` để in kết quả, so sánh `expected`, in `Match`.
- Thêm block `if __name__ == "__main__"` với `argparse`, hỗ trợ `--gemm`, `--config`, `--engine`.
- Thêm kernel `standalone_gemm(A, B, C, rows, cols)`.

---

### Lỗi 3 — Cộng địa chỉ SRAM/Accumulator hai lần

**File:** `generators/fsa/src/main/scala/fsa/ExecutionPlan.scala`  
**Liên quan:** `generators/fsa/src/main/scala/fsa/MatrixEngineController.scala:114,120`

**Triệu chứng:** kết quả GEMM sai giá trị (garbage), không phải 32.

**Nguyên nhân:**
- `MatrixEngineController` đã tự tăng địa chỉ mỗi lần đọc:
  ```scala
  when(io.sp_read.fire)  { rs1.addr := (rs1.addr.zext + rs1.stride).asUInt }
  when(io.acc_read.fire) { rs2.addr := (rs2.addr.zext + rs2.stride).asUInt }
  ```
- Trong `SpReadDesc`/`AccReadDesc` lại cộng thêm offset theo timer:
  ```scala
  // SAI: cộng lần thứ hai
  r.addr := rs1.addr + (timer - cycle.U) * rs1.stride
  ```

**Sửa:** descriptor chỉ trả về địa chỉ gốc, để controller tự tăng.

```scala
r.addr := rs1.addr   // SpReadDesc
r.addr := rs2.addr   // AccReadDesc
```

**Sơ đồ nguyên nhân:**

```
timer tăng ──► MatrixEngineController: addr += stride   (lần 1)
                        │
                        └──► SpReadDesc/AccReadDesc: addr + (timer-cycle)*stride  (lần 2)
                                             │
                                             ▼
                                   địa chỉ nhảy gấp đôi → đọc sai hàng
```

---

### Lỗi 4 — `fence(stop=True)` bắn trước khi store vào DMA (lỗi chính)

**File:** `generators/fsa/src/main/scala/fsa/AXI4FSA.scala:136-141`

**Triệu chứng:**
- Output chỉ có 42/1024 phần tử đúng.
- Các hàng `0, 4, 8, 12, 16, 20` có tiền tố lần lượt `12, 10, 8, 6, 4, 2` phần tử bằng 32; các hàng còn lại bằng 0.
- Debug cho thấy accumulator ghi đủ 32 hàng × 32 cột = toàn 32 vào AccRAM, nhưng DMA store chỉ đọc được 8 beat/port rồi dừng.

**Bằng chứng từ log debug:**

```
# Trước khi sửa
FEN c=270 fv=1 fr=1 stop=1 dmaDone=1 mxDone=1 busy=0 dv=0 sd=1   ← fence stop bắn
DMAB c=271 instv=1 ...                                            ← store mới vào DMA
NR0 c=274 ... NR0 c=281 ...                                       ← store đọc được 8 beat rồi dừng
```

**Nguyên nhân:**
- Decoder có thể đưa lệnh `store` (DMA) và lệnh `fence` ra **cùng một chu kỳ**.
- `dmaDone`/`mxDone` lại dùng `RegNext(...)`, nên phản ánh trạng thái của chu kỳ **trước** — lúc store chưa vào DMA.
- Vì vậy `fence(stop=True)` thấy `dmaDone=1`, bắn `set_done`, test kết thúc khi store còn đang chạy dở → dump DRAM chỉ có dữ liệu một phần.

**Timeline trước khi sửa:**

```
cycle:        269        270        271        272 ... 281
              |          |          |          |
decoder:      store?     FENCE      -          -
dmaInst.valid 0          0          1 (store)  -
DMA busy      0          0          0→1       1
dmaDone       1 (stale)  1 (stale)  -          -
fence.ready   -          1  ◄── BẮN SỚM
set_done      -          1  ◄── test kết thúc
store NR      -          -          274 ...    281 (dừng giữa chừng)
```

**Sửa:** tính `dmaDone`/`mxDone` tổ hợp, bao gồm cả lệnh đang ở output decoder (sắp vào queue):

```scala
// Trước
val dmaDone = RegNext(!(dma.module.io.busy || dmaInst.valid), init = false.B)
val mxDone  = RegNext(!(fsa.io.busy || mxInst.valid), init = false.B)

// Sau
val dmaDone = !(decoder.io.outDMA.valid || dmaInst.valid || dma.module.io.busy)
val mxDone  = !(decoder.io.outMx.valid  || mxInst.valid  || fsa.io.busy)
```

**Timeline sau khi sửa:**

```
cycle:        270        271        272 ... 348
              |          |          |          |
decoder:      FENCE      -          -          -
outDMA.valid  1 (store)  0          0          0
dmaInst.valid 0          1          1→0        0
DMA busy      0          1          1          0
dmaDone       0  ◄── fence chờ
fence.ready   0          0          0          1  ◄── chỉ bắn khi store xong
set_done      -          -          -          1
```

**Sơ đồ khối đường đi lệnh:**

```
            ┌──────────────┐    ┌──────────┐    ┌───────────┐
raw inst ──►│   Decoder    ├───►│ dmaInst  ├───►│    DMA    ├──► AXI → DRAM
            │ (merger 3/4) │    │  Queue   │    │ load/store│
            └──────┬───────┘    └──────────┘    └───────────┘
                   │ outFence
                   ▼
            ┌──────────────┐
            │ fenceReady = │◄── dmaDone = !(outDMA.valid || dmaInst.valid || busy)
            │ dmaDone &&   │◄── mxDone  = !(outMx.valid  || mxInst.valid  || fsa.busy)
            │ mxDone       │
            └──────────────┘
```

---

### Lỗi 5 — Store `sem=None` không bao giờ dequeue

**File:** `generators/fsa/src/main/scala/fsa/dma/LSQ.scala:53`

**Triệu chứng:** sau khi sửa race ở trên, nếu store dùng `sem=None` thì DMA `busy` kẹt vĩnh viễn, fence chờ mãi (treo).

**Nguyên nhân:**
- `BaseLoadStoreQueue` chỉ dequeue khi `io.semRelease.fire`.
- Với `sem=None`, `releaseValid=False` → `doSemRelease=False` → `storeSemRelease.valid=False` → `io.semRelease.ready=False` → `deqPtr` không tăng → `busy` kẹt.

**Sửa:** entry không có release thì tự dequeue khi đã xong (`rRepeat == 0`):

```scala
// Trước
when(io.semRelease.fire) {
  entryValid(deqPtr.value) := false.B
  deqPtr.inc()
}

// Sau
when(io.semRelease.fire || (io.semRelease.valid && !deqEntry.req.releaseValid)) {
  entryValid(deqPtr.value) := false.B
  deqPtr.inc()
}
```

**Sơ đồ:**

```
store xong (rRepeat == 0)
        │
        ├── releaseValid = true  ──► chờ semRelease.ready ──► dequeue
        │
        └── releaseValid = false ──► dequeue ngay (sửa mới)
```

---

### Lỗi 6 — Typo trong `fenceReady`: dùng `dma` thay vì `matrix`

**File:** `generators/fsa/src/main/scala/fsa/AXI4FSA.scala:138-140`

**Trước:**
```scala
val fenceReady = (!decoder.io.outFence.bits.dma || dmaDone) &&
  (!decoder.io.outFence.bits.dma || mxDone)   // SAI: phải là matrix
```

**Sau:**
```scala
val fenceReady = (!decoder.io.outFence.bits.dma || dmaDone) &&
  (!decoder.io.outFence.bits.matrix || mxDone)
```

**Hệ quả:** fence có `mx=True, dma=False` trước đây không chờ Matrix Engine. Với GEMM hiện tại `dma=True` nên không lộ ra, nhưng đây là bug tiềm ẩn cho các kernel chỉ chờ MX.

---

## 4. Sơ đồ luồng GEMM

### 4.1. Chuỗi lệnh trong `standalone_gemm`

```
 ┌─────────────────────────────────────────────────────────────────────┐
 │ 0. load_tile(A)          DMA: DRAM → SPAD                            │
 │ 1. mx_load_stationary    MX : SPAD → PE weight registers             │
 │ 2. load_tile(B)          DMA: DRAM → SPAD                            │
 │ 3. mx_gemm               MX : SA compute → AccRAM                    │
 │ 4. fence(stop=False)     chờ MX + DMA trước đó                       │
 │ 5. store_tile(D)         DMA: AccRAM → DRAM                          │
 │ 6. fence(stop=True)      chờ store xong → set_done                   │
 └─────────────────────────────────────────────────────────────────────┘
```

### 4.2. Data path

```
 DRAM ──DMA load──► SPAD ──► InputDelayer ──► Systolic Array 32×32
                                                   │
                                                   ▼
                                          OutputDelayer (skew)
                                                   │
                                                   ▼
                                            Accumulator (INT32)
                                                   │
                                                   ▼
                                              AccRAM (33×32)
                                                   │
                                          DMA store (narrow read)
                                                   │
                                                   ▼
                                                 DRAM
```

### 4.3. Điểm debug đã dùng

```
 ┌─────────────────────┬──────────────────────────────────────────────┐
 │ Debug point         │ Ý nghĩa                                      │
 ├─────────────────────┼──────────────────────────────────────────────┤
 │ FW  (FSA.scala)     │ AccRAM fullWrite: addr + w0/w31              │
 │ NR  (FSA.scala)     │ DMA narrow read AccRAM: addr/sub/data        │
 │ SQ  (LSQ.scala)     │ StoreQueue: AW/W handshake, beat count       │
 │ DMAB(DMA.scala)     │ DMA busy components + instruction fire       │
 │ FEN (AXI4FSA.scala) │ fence valid/ready, dmaDone/mxDone, set_done  │
 └─────────────────────┴──────────────────────────────────────────────┘
```

Các debug print này **đã được gỡ bỏ** khỏi code cuối cùng.

---

## 5. Kết quả kiểm chứng

### 5.1. Trước khi sửa (ones @ ones, kỳ vọng 32)

```
nonzero = 42
per row = [12, 0, 0, 0, 10, 0, 0, 0, 8, 0, 0, 0, 6, 0, 0, 0, 4, 0, 0, 0, 2, 0, ...]
Match: False
```

### 5.2. Sau khi sửa race, ones @ ones

```
nonzero = 1024
per row = [32, 32, ..., 32]
Match: True
```

### 5.3. Sau khi sửa cuối cùng, ones @ identity

```
nonzero = 1024
per row = [1, 1, ..., 1]
Match: True
```

---

## 6. Lệnh build & chạy

```bash
# 1. Build RTL + simulator
cd /data/namcv10/chipyard-fsa/sims/verilator
source ../../env.sh
make verilog CONFIG=AXI4FSA32X32Int8Config
make -j8 CONFIG=AXI4FSA32X32Int8Config

# 2. Chạy test GEMM
cd /data/namcv10/chipyard-fsa/generators/fsa/python
source .venv/bin/activate
export PYTHONPATH="/data/namcv10/chipyard-fsa/generators/easyfloat:$PYTHONPATH"
python3 main.py --config AXI4FSA32X32Int8Config --engine Verilator --gemm
```

> Lưu ý: phải dùng Python trong `.venv` (system `python3` không có `torch`).

---

## 7. Việc còn lại / ghi chú

- Đường attention (không dùng `--gemm`) hiện vẫn lỗi assertion `mem.shape == tile.shape` trong `fsa/kernel.py`; lỗi này có sẵn, không liên quan thay đổi GEMM lần này.
- Nên chạy lại bộ test cocotb (`generators/fsa/cocotb/`) và các test attention sau khi ổn định để đảm bảo hai sửa đổi RTL (`AXI4FSA.scala`, `LSQ.scala`) không gây hồi quy.
- Các debug print tạm thời đã được gỡ; nếu cần điều tra tiếp, có thể thêm lại theo mục 4.3.
