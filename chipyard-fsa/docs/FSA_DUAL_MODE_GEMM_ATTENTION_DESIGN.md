# Thiết kế Kiến trúc Fused Systolic Array (FSA) Dual-Mode: GEMM & Attention INT8 Cho GPT-2 124M Trên Xilinx ZCU102

**Ngày lập:** 02/11/2026  
**Dự án:** `/data/namcv10/chipyard-fsa`  
**Tác giả:** Kỹ sư Trưởng Kiến trúc Phần cứng NPU/FPGA  
**Mục tiêu:** Bổ sung tập lệnh GEMM độc lập, hoàn thiện kiến trúc Dual-Mode (GEMM + Attention), giải quyết bài toán $d_{head} = 64$ trên mảng $32 \times 32$ bằng 2-Pass $K$-tiling Online Softmax, tối ưu hóa định dạng dữ liệu Fixed-Point/INT8 nhằm đảm bảo chặn cận sai số (Perplexity) cho mô hình GPT-2 124M trên FPGA Xilinx ZCU102.

---

## 1. Tổng quan các điểm nghẽn và Các nội dung bắt buộc phải sửa (What Will Be Fixed)

Hiện tại, mã nguồn của FSA ban đầu được thiết kế theo bài báo khoa học (*"SystolicAttention: Fusing FlashAttention within a Single Systolic Array"*, arXiv:2507.11331v1) với giả định chạy FP16/BF16 và kích thước mảng bằng đúng chiều vector đặc trưng ($B_c = N_{ROWS} = d$). Khi hạ xuống kiến trúc mảng $32 \times 32$ với lượng tử hóa INT8 chạy mô hình thực tế GPT-2 124M, hệ thống gặp phải các vấn đề sau và cần được sửa chữa dứt điểm:

### 1.1. Sửa nghẽn Head Dimension: 2-Pass $K$-Tiling cho $d_{head} = 64$ trên mảng $32 \times 32$
* **Hiện trạng lỗi:** Cấu hình `fsa32x32` chỉ có $N_{ROWS} = 32$. Với GPT-2 124M, $d_{model} = 768, n_{heads} = 12 \implies d_{head} = 64$. File `FSAConfig.scala` cũ phải ép `headDim = 32` (`AXI4FSA32X32Int8AttentionConfig`) để chạy test đồ chơi.
* **Giải pháp sửa đổi:**
  * Chia phép nhân tích vô hướng $S = Q K^T$ thành 2 pass:
    $$S_{i, j} = Q_{i, 0:31} K_{j, 0:31}^T + Q_{i, 32:63} K_{j, 32:63}^T = S^{(0)}_{i, j} + S^{(1)}_{i, j}$$
  * **Pass 1 ($K_0$):** Tính $S^{(0)}$, tìm partial rowmax $m^{(0)}$, sinh partial unscaled score. Lưu $S^{(0)}$ hoặc tích lũy $O^{(0)} = P^{(0)} V_0$ vào bộ đệm phụ (Partial Score Buffer - PSB).
  * **Pass 2 ($K_1$):** Đọc $K_1$, tính $S^{(1)}$, cộng dồn với $S^{(0)}$ để tìm global rowmax $m = \max(m^{(0)}, m^{(1)})$.
  * **Rescaling Compensation:** Sử dụng hệ số bù mũ $\alpha = 2^{m^{(0)} - m}$ và $\beta = 2^{m^{(1)} - m}$ để cân bằng mẫu số $\ell = \ell^{(0)} \alpha + \ell^{(1)} \beta$ và bù tỷ lệ ma trận đầu ra $O = O^{(0)} \alpha + O^{(1)} \beta$.

### 1.2. Bổ sung hỗ trợ Causal Masking (Tam giác nhân quả cho GPT-2)
* **Hiện trạng:** Phần cứng baseline của bài báo chỉ hỗ trợ ma trận đầy đủ (non-causal). Trong kiến trúc autoregressive decoder của GPT-2, token tại vị trí $i$ không được attend vào token $j > i$.
* **Giải pháp sửa đổi:**
  * Tận dụng bit `causal` đã có trong `MatrixInstructionAcc`.
  * Tại hàng so sánh CMP hoặc tại bộ trễ ngõ vào `InputDelayer`, kích hoạt tín hiệu ép các phần tử $j > i$ về giá trị âm vô cùng biểu diễn bằng số nguyên nhỏ nhất (với INT32 là $-2^{31}$ hoặc giá trị bảo hòa âm), đảm bảo $e^{-\infty} = 0$, loại bỏ hoàn toàn rò rỉ token tương lai.

### 1.3. Khắc phục suy hao độ chính xác lượng tử hóa INT8 trong Softmax
* **Hiện trạng:** Giá trị $(S - m) \cdot \text{scale}$ trong `Int8MacUnit.scala` bị clamp cứng vào $[-8, 0]$ ở định dạng $Q4.4$. Trọng số xác suất $P$ bị nén xuống 8-bit $[0, 127]$, làm biến mất các xác suất nhỏ ($< 1/128$), gây hiện tượng suy sụp entropy của attention.
* **Giải pháp sửa đổi:**
  * Nâng độ phân giải đầu vào hàm exp từ $Q4.4$ lên $Q5.3$ hoặc $Q8.8$, mở rộng dải từ $[-16.0, 0.0]$.
  * Bảng tra / xấp xỉ tuyến tính từng đoạn (Piecewise Linear - PWL) tăng từ 8 đoạn lên 16 đoạn không đều (non-uniform segments), tập trung mật độ điểm ở vùng gần $0$ (nơi gradient của $2^x$ dốc nhất).
  * Chuẩn hóa trung gian $P$ giữ ở định dạng không dấu 8-bit $U8$ $[0, 255]$ khi nhân với $V$ thay vì có dấu $[0, 127]$, tăng gấp đôi dải động biểu diễn.

### 1.4. Hoàn thiện Dual-Mode: Tích hợp Lệnh GEMM Độc lập
* **Hiện trạng:** FSA ban đầu chỉ chạy fused attention (`ATTN_SCORE`, `ATTN_VALUE`, `ATTN_NORM`). Các lớp Fully-Connected / MLP của GPT-2 (chiếm $>60\%$ FLOPs) không thể tận dụng mảng systolic nếu thiếu GEMM.
* **Giải pháp sửa đổi:**
  * Hiện thực hóa mã lệnh `MxFunc.GEMM = 5.U`.
  * Xây dựng `GEMMExecPlan`: cấu hình mảng hoạt động theo cơ chế Output-Stationary hoặc Weight-Stationary trực tiếp, bypass khối CMP và khối exp, xuất dữ liệu dồn thẳng vào AccRAM qua `ACC_SA_DIRECT`.

---

## 2. Định dạng Dữ liệu Tối ưu (Appropriate Data Types)

Để triệt tiêu lỗi tràn số, tránh underflow và duy trì Perplexity của GPT-2 124M sau lượng tử hóa (PTQ/QAT) không bị suy giảm quá $0.5\%$, kiến trúc phân bổ kiểu dữ liệu như sau:

| Tên biến / Thành phần | Kiểu dữ liệu phần cứng | Định dạng số học | Miền giá trị | Mục đích & Lý do kỹ thuật |
|---|---|---|---|---|
| **$Q, K, V$ (Inputs)** | `SInt(8.W)` | INT8 đối xứng | $[-127, 127]$ | Tiết kiệm băng thông bộ nhớ và BRAM, khớp với chuẩn lượng tử hóa phổ biến. |
| **Weights ($W_{attn}, W_{mlp}$)** | `SInt(8.W)` | INT8 đối xứng | $[-127, 127]$ | Phục vụ các tầng Linear / FFN trong chế độ GEMM. |
| **Partial Sum $S_{ij} = Q K^T$** | `SInt(32.W)` | INT32 nguyên | $[-2^{31}, 2^{31}-1]$ | Tích lũy $32$ tích $8\text{-bit} \times 8\text{-bit}$. Cần tối thiểu 22 bit, chọn 32-bit tránh tràn số tuyệt đối. |
| **Max value $m$** | `SInt(32.W)` | INT32 nguyên | $[-2^{31}, 2^{31}-1]$ | Lưu trữ giá trị lớn nhất của hàng $S$ trên thanh ghi CMP. |
| **Scale factor $\frac{\log_2 e}{\sqrt{64}}$** | `UInt(8.W)` | Fixed-point $Q1.7$ | $[0, 1.99]$ | Với $d=64$, scale $= \frac{1.442695}{8} \approx 0.180337 \to \text{round}(0.180337 \times 128) = 23$. |
| **Normalized Score $x$** | `SInt(12.W)` | Fixed-point $Q5.7$ | $[-16.0, 0.0]$ | Dải rộng gấp đôi $Q4.4$ cũ, đủ biểu diễn độ chênh lệch điểm số lớn mà không bị bão hòa. |
| **Exp Output $2^x$** | `UInt(16.W)` | Fixed-point $Q0.16$ | $[0, 1.0)$ | Đầu ra của bộ PWL, bảo toàn 16-bit phân giải trước khi lượng tử hóa sang xác suất. |
| **Attention Matrix $P$** | `UInt(8.W)` | Unsigned INT8 ($U8$) | $[0, 255]$ | Lượng tử hóa xác suất sang 8-bit không dấu để nhân với $V$ trong mảng systolic. |
| **Denominator $\ell = \sum P$** | `UInt(24.W)` | Fixed-point $Q16.8$ | $[0, 2^{24}-1]$ | Tích lũy tổng xác suất các token, tránh tràn khi chuỗi dài $L=1024$. |
| **Reciprocal $1/\ell$** | `UInt(24.W)` | Fixed-point $Q0.24$ | $[0, 1.0)$ | Kết quả từ khối chia pipeline `2^24 / denomReg`. |
| **Output $O = P \cdot V$** | `SInt(32.W)` | INT32 nguyên | $[-2^{31}, 2^{31}-1]$ | Tích lũy ngõ ra trước khi chuẩn hóa và khử lượng tử. |

---

## 3. Thiết kế Chi tiết: Cách Bổ sung Lệnh GEMM Độc lập (Adding GEMM Instruction)

Chế độ GEMM được tích hợp trực tiếp vào phần cứng FSA thông qua 4 lớp: ISA, Execution Plan, Controller/Datapath và Python API.

### 3.1. Định nghĩa trong ISA (`ISA.scala` & `MatrixInstruction.scala`)
* Trong `fsa.isa.ISA.MxFunc`:
  ```scala
  object MxFunc {
    def LOAD_STATIONARY          = 0.U
    def ATTENTION_SCORE_COMPUTE  = 1.U
    def ATTENTION_VALUE_COMPUTE  = 2.U
    def ATTENTION_LSE_NORM_SCALE = 3.U
    def ATTENTION_LSE_NORM       = 4.U
    def GEMM                     = 5.U // Mã lệnh GEMM độc lập
  }
  ```
* Cấu trúc lệnh GEMM kế thừa `MatrixInstruction` (12 bytes):
  * `header.func = MxFunc.GEMM`
  * `spad.addr`: Địa chỉ bắt đầu của ma trận động $B$ trong Scratchpad SRAM.
  * `spad.stride`: Bước nhảy dòng của ma trận $B$.
  * `acc.addr`: Địa chỉ nạp ma trận tích lũy $C$ trong Accumulator RAM (hoặc ghi đè $D$).
  * `acc.zero`: Nếu `= 1`, xóa tích lũy ban đầu ($C = 0$); nếu `= 0`, cộng dồn vào giá trị cũ ($D = A \cdot B + C$).

### 3.2. Thiết lập Kế hoạch Thực thi (`GEMMExecPlan.scala`)
Trong chế độ GEMM, ma trận $A$ đã được nạp tĩnh trong PEs qua lệnh `LOAD_STATIONARY`. Khi lệnh `GEMM` được phát:
```scala
class GEMMExecPlan(val rows: Int, val cols: Int) extends ExecutionPlan {
  /****** Tính D = Stationary_A @ Moving_B + AccRAM_C ******/
  // 1. Đọc ma trận B từ Scratchpad SRAM
  readScratchPad(0, rows, None)
  releaseSemaphore(rows - 1)

  // 2. Cấu hình hàng CMP ở đỉnh mảng truyền thẳng 0 (Bypass Softmax)
  setComparator(0, rows, CmpControlCmd.PROP_ZERO)

  // 3. Kích hoạt dòng dữ liệu đi xuống (Down-flow) qua mảng systolic
  mac.flow_down(1, rows)
  acc_ui.flow_down(1, rows)
  flow_lr.flow_down(1, rows)

  // 4. Đồng bộ giải phóng xung đột tài nguyên
  setConflictFree(2 * rows - 2)

  // 5. Đọc giá trị bias/acc từ AccRAM và cộng trực tiếp với kết quả mảng
  readAccRAM(rows + cols - 1, rows, None)
  setAccumulator(rows + cols, rows, AccumulatorCmd.ACC_SA_DIRECT)
}
```

### 3.3. Đường truyền Dữ liệu PE & Bộ Tích lũy (Datapath Bypass)
* **Tại mỗi PE (`Int8MacUnit`):** Khi lệnh là GEMM, bộ chuyển mạch (Mux) bỏ qua khối `Split` và bảng `PWL Exp2`. Phép nhân $A_{ik} \times B_{kj}$ đi thẳng vào bộ cộng tích lũy 32-bit dọc theo đường truyền đi xuống:
  $$\text{accResult} = \text{in\_c} + (A \times B)$$
* **Tại Accumulator (`Int32AccUnit`):** Sử dụng lệnh `ACC_SA_DIRECT`:
  $$\text{out} = \text{sa\_in} + \text{sram\_in}$$
  Kết quả được ghi ngược lại vào AccRAM mà không phải đi qua bộ chia nghịch đảo ($1/\ell$) hay chuẩn hóa softmax.

### 3.4. Giao diện Python Frontend (`fsa/kernel.py` & `main.py`)
Người dùng có thể gọi trực tiếp hàm GEMM trong Python:
```python
@F.kernel(device="verilator_sim")
def standalone_gemm(A: MTile, B: MTile, C: MTile, rows: int, cols: int):
    # 1. Cấp phát vùng nhớ trên Scratchpad SRAM và AccRAM
    A_spad = F.alloc_spad((rows, cols), dtype=int8)
    B_spad = F.alloc_spad((rows, cols), dtype=int8)
    C_acc  = F.alloc_accum((rows, cols), dtype=int32)

    # 2. DMA Load ma trận A và B từ DRAM vào SRAM
    F.load_tile(A, A_spad)
    F.load_tile(B, B_spad)

    # 3. Nạp A vào mảng PE (Stationary)
    F.load_stationary(A_spad)

    # 4. Thực thi GEMM: A_stationary @ B_moving -> C_acc
    F.gemm(B_spad, C_acc, zero_accum=True)

    # 5. DMA Store kết quả từ AccRAM về DRAM C
    F.store_tile(C_acc, C)
```

---

## 4. Giải pháp Kiến trúc cho $d_{head} = 64$ với 2-Pass $K$-Tiling Online Softmax

Do $d_{head} = 64$ gấp đôi số hàng $N_{ROWS} = 32$, chuỗi xử lý FlashAttention được thiết kế thành 2 pass liên hoàn:

```
Pass 1 (K0, V0):
  Q (32x32) x K0^T (32x32) ──► S^(0) ──► CMP: m^(0) = rowmax(S^(0))
                                  │
                                  └──► Exp(S^(0) - m^(0)) ──► P^(0)
                                                                │
                                      V0 (32x32) x P^(0) ───────┴──► O^(0), l^(0)
                                                                     [Lưu vào PSB]

Pass 2 (K1, V1):
  Q (32x32) x K1^T (32x32) ──► S^(1) ──► CMP: m^(1) = rowmax(S^(1))
                                  │
                                  ├──► Global Max: m = max(m^(0), m^(1))
                                  ├──► Rescale Pass 1: alpha = 2^(m^(0) - m)
                                  ├──► Rescale Pass 2: beta  = 2^(m^(1) - m)
                                  │
                                  └──► Exp(S^(1) - m) ──► P^(1)
                                                            │
                                      V1 (32x32) x P^(1) ───┴──► O^(1), l^(1)

Tổng hợp cuối cùng:
  l_final = l^(0) * alpha + l^(1) * beta
  O_final = O^(0) * alpha + O^(1) * beta
  O_out   = O_final / l_final  (Attn LSE Norm)
```

* **Bộ đệm điểm số cục bộ (Partial Score Buffer - PSB):** Được cấu hình từ một phân vùng riêng biệt trong AccRAM ($32 \text{ rows} \times 32 \text{ cols} \times 32\text{-bit} = 4 \text{ KB}$).
* **Khối Bù Tỷ Lệ (Rescaling Compensation Unit - RCU):**
  * Nằm trực tiếp bên trong `Accumulator.scala`.
  * Nhận tín hiệu chênh lệch $\Delta m = m^{(0)} - m$ từ hàng CMP.
  * Thực hiện phép dịch bit hoặc nhân phần cứng với hệ số $\alpha = 2^{\Delta m}$ trên giá trị $O^{(0)}$ và $\ell^{(0)}$ đã lưu trước khi cộng với $O^{(1)}$ và $\ell^{(1)}$.
  * Nhờ đó, thuật toán đảm bảo tương đương toán học $100\%$ với chuẩn FlashAttention-2 mà không cần bộ nhớ ngoài.

---

## 5. Ước tính Tài nguyên Phần cứng trên FPGA Xilinx ZCU102

Nền tảng mục tiêu: **AMD/Xilinx Zynq UltraScale+ XCZU9EG (ZCU102)**
* Ngân sách khả dụng: **274,080 CLB LUTs**, **548,160 CLB FFs**, **2,520 DSP48E2 Slices**, **912 BRAM36 blocks (32.1 Mb)**.

### Bảng phân rã tài nguyên ước tính (Resource Breakdown)

| Khối chức năng (Submodule) | LUTs | Flip-Flops (FFs) | DSP48E2 Slices | BRAM36 Blocks | Ghi chú thiết kế tối ưu |
|---|---|---|---|---|---|
| **$32 \times 32$ PE Grid Core** | 52,000 | 68,000 | 1,024 | 0 | Mỗi DSP48E2 gộp 1 bộ nhân $8\times 8$ + tích lũy 32-bit; LUT dùng cho logic PWL, Split & Mux. |
| **Hàng CMP Array (32 units)** | 3,800 | 4,200 | 0 | 0 | 32 bộ so sánh/trừ 32-bit pipelined + thanh ghi lưu $m^{(0)}, m^{(1)}$. |
| **Scratchpad SRAM (SPAD)** | 2,500 | 1,800 | 0 | 32 | $48 \text{ rows} \times 32 \text{ cols} \times 8\text{-bit}$ dual-port banked RAM. |
| **Accumulator & AccRAM (PSB)** | 6,500 | 7,200 | 64 | 32 | AccRAM chứa $O$ và $S^{(0)}$; DSP dùng cho khối chia reciprocal $Q0.24$ và nhân rescale. |
| **Dual AXI4 DMA & LSQ** | 12,000 | 14,000 | 0 | 16 | Bộ điều khiển DMA 2D đa kênh kết nối HP Port của Zynq PS. |
| **Instruction Decoder & Dual FSM** | 4,200 | 5,100 | 0 | 0 | Hai FSM điều khiển lịch cycle-by-cycle độc lập cho DMA và Matrix Engine. |
| **Top-Level AXI Interconnect & Misc** | 5,000 | 6,500 | 0 | 4 | Giao tiếp AXI4-Lite config, reset, clock crossing domain. |
| **TỔNG CỘNG TIÊU THỤ (Estimated)** | **86,000** | **106,800** | **1,088** | **84** | **Chiếm dụng an toàn trên ZCU102** |
| **Khả dụng trên ZCU102 (Budget)** | **274,080** | **548,160** | **2,520** | **912** | |
| **Tỷ lệ sử dụng (%)** | **~31.4%** | **~19.5%** | **~43.2%** | **~9.2%** | **Tuyệt đối không bị nghẽn routing hay BRAM!** |

### Đánh giá Tính khả thi Tần số hoạt động (Timing Closure)
* Với tỷ lệ sử dụng LUT chỉ $\approx 31\%$ và DSP $\approx 43\%$, thiết kế tránh được hoàn toàn hiện tượng nghẽn định tuyến (routing congestion).
* Các đường truyền systolic được chèn thanh ghi pipeline đều đặn giữa các PEs.
* Tần số mục tiêu trên ZCU102 (Speed Grade -2): **250 MHz - 300 MHz**, đảm bảo thông lượng tính toán đạt:
  $$\text{Peak Throughput} = 32 \times 32 \times 2 \text{ OP/cycle} \times 250 \text{ MHz} = \mathbf{512 \text{ GOPS (INT8)}}.$$

---

## 6. Nhật ký Hiện thực Hóa Chi tiết (Implementation Details: Tasks 1, 2, 3, 4)

Toàn bộ 4 nhiệm vụ kỹ thuật cốt lõi đã được hiện thực hóa và kiểm chứng thành công trong mã nguồn RTL Chisel và Python driver:

### 6.1. Task 1: Hiện thực hóa 2-Pass K-Tiling RTL ($d_{head} = 64$)
* **Bổ sung Opcodes mới vào ISA:**
  * `ATTENTION_SCORE_PRE = 6.U`: Thực thi Pass 1 ($S_0 = Q_0 K_0^T$), lưu $S_0$ trực tiếp vào AccRAM mà không kích hoạt chuỗi Softmax.
  * `ATTENTION_SCORE_ACCUM = 7.U`: Thực thi Pass 2 ($S = S_0 + Q_1 K_1^T$), đọc $S_0$ từ AccRAM đẩy ngược lên mảng PE qua `bottom_data`, cộng dồn điểm số, kích hoạt tìm max, exp2 PWL và tích lũy mẫu số $L$.
* **Mở rộng Datapath mảng Systolic Array:**
  * Bổ sung cổng IO `bottom_data: Vec(cols, ev.accType)` vào `SystolicArray.scala`, nối trực tiếp từ cổng đọc của AccRAM thay vì gán cứng bằng 0.
  * Kết nối `readAccRAM` và `flow_du` trong `AttentionScoreExecPlan` khi cờ `isAccumulate = true`.

### 6.2. Task 2: Kích hoạt Causal Masking trong phần cứng CMP
* **Cơ chế Causal Counter trong `CmpControl`:**
  * Bổ sung trường `causal: Bool()` và `causalCounter: UInt(8.W)` vào `CmpControl`.
  * Trong `ExecutionPlan.scala`: `ctrl.causal := rs2.causal`, `ctrl.causalCounter := timer - cycle.U + 1.U`. Tại mỗi chu kỳ tương ứng với hàng truy vấn $r$, `causalCounter` khởi tạo bằng $r + 1$ (số phần tử không bị mask của hàng $r$).
* **Xử lý Masking tại từng khối CMP (`CMP.scala`):**
  * Tín hiệu điều khiển truyền từ trái qua phải (cột 0 đến cột 31), mỗi cột giảm `causalCounter` đi 1 đơn vị:
    $$C_{c+1} = \max(0, C_c - 1)$$
  * Khi `causal = true` và $C_c = 0$ (nghĩa là cột $c > r$ nằm ngoài tam giác nhân quả):
    $$d_{input} = \text{accType.minimum} \quad (-2^{31})$$
  * Điểm số bị ép về âm vô cùng, dẫn tới xác suất sau hàm exp: $P[r, c] = 2^{-\infty} = 0$, triệt tiêu hoàn toàn rò rỉ token tương lai.

### 6.3. Task 3: Nâng cấp Độ chính xác Số học Softmax INT8
* **Nâng định dạng Fixed-point từ $Q4.4$ lên $Q5.7$:**
  * Đầu vào exp: mở rộng dải biểu diễn từ $[-8.0, 0.0]$ sang $[-16.0, 0.0]$ (tương ứng $[-2048, 0]$ trong $Q5.7$).
  * Giá trị $(S - \text{max}) \cdot \text{scale}$ không bị chia mất phần bù (loại bỏ phép dịch `>> 7`), giữ nguyên độ phân giải 7-bit thập phân.
* **Mở rộng bảng xấp xỉ tuyến tính từng đoạn (PWL) từ 8 lên 16 đoạn:**
  * `exp2PwlPieces = 16`, bao phủ trọn vẹn dải $[-16.0, 0.0]$ với độ rộng mỗi đoạn là $1.0$ (128 đơn vị $Q5.7$).
  * 16 giá trị chặn (Intercepts): $B_k = 2^{k-16} \cdot 2^{24} = 2^{k+8}$ ($k = 0 \dots 15$).
  * 16 giá trị hệ số góc (Slopes): $S_k$ với $k \ge 8$ ứng với các lũy thừa của 2, $k < 8$ được bảo toàn để tránh underflow.
  * 4-bit LSB của intercept được mã hóa để PE tự động bắt đúng đoạn PWL trong 16 chu kỳ streaming.
  * Đồng bộ định dạng trong cả `Int8MacUnit` (mảng PE) và `Int32AccUnit` (khối Accumulator).
* **Mở rộng bộ đệm AccRAM trong cấu hình phần cứng:**
  * Nâng `accRows` từ 33 lên 128 trong `AXI4FSA32X32Int8AttentionConfig` để chứa đồng thời $S_0$ (32 hàng), $O_0$ (32 hàng), $O_1$ (32 hàng) và $L$ (1 hàng).

### 6.4. Task 4: Cập nhật Python Driver Hỗ trợ Kernel 2-Pass $d_{head} = 64$
* **Hàm Kernel `scaled_dot_product_attention_2pass`:**
  * Tự động chia $Q, K, V_t$ theo chiều $d$ thành 2 nửa: $Q_0, Q_1$, $K_0, K_1$, $V_{0, t}, V_{1, t}$ kích thước $(32, 32)$.
  * Thực hiện Pass 1 với `mx_attn_score_pre` ghi $S_0$ vào AccRAM.
  * Thực hiện Pass 2 với `mx_attn_score(accumulate=True, s0=S0_tile, causal=causal and i==j)`.
  * Thực hiện Value phase với 2 lần gọi `mx_attn_value` cho $V_{0, t}$ và $V_{1, t}$.
  * Chuẩn hóa đầu ra với `mx_reciprocal` và `mx_attn_lse_norm` cho cả 2 nửa $O_{0, t}$ và $O_{1, t}$.
* **Định tuyến thông minh trong `main.py`:**
  * Khi $d = bc$: tự động gọi kernel 1-pass tiêu chuẩn.
  * Khi $d = 2 \cdot bc$ ($d=64$ trên mảng $32 \times 32$): tự động gọi kernel 2-pass `scaled_dot_product_attention_2pass`.
  * Bổ sung cờ CLI `--d` cho phép người dùng tùy chọn chiều head ($32$ hoặc $64$).

---
*Tài liệu này được biên soạn độc quyền cho hệ thống Chipyard-FSA và lưu trữ tại thư mục `docs` để làm tài liệu chuẩn đặc tả phần cứng.*
