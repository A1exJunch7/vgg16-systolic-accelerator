// corelet: everything except the SRAMs (this is the part mapped onto the FPGA).
//
//   xmem_q (act/weight SRAM read data)
//      -> L0 (one FIFO per row, staggered read)
//      -> 8x8 mac_array (weights and activations enter from the west)
//      -> OFIFO (one FIFO per column)
//      -> pmem_d -> psum SRAM
//   psum SRAM read data (pmem_q) -> SFU (accumulate + ReLU) -> sfp_out
//                                                          -> pmem_d (write-back)
//
// inst bit map (from core_tb.v):
//   [33] acc       [32] CEN_pmem  [31] WEN_pmem  [30:20] A_pmem
//   [19] CEN_xmem  [18] WEN_xmem  [17:7] A_xmem
//   [6] ofifo_rd   [5] ififo_wr   [4] ififo_rd
//   [3] l0_rd      [2] l0_wr      [1] execute    [0] load
// The SRAM control fields are decoded in core.v; corelet uses the rest.
//
// This project has no IFIFO, so the two IFIFO bits are spare:
//   [4] (core_tb: ififo_rd) is reused as relu_bypass for the SFU.
//       0 = sfp_out is ReLU(sum) (default), 1 = sfp_out is the raw sum.
//   [5] (core_tb: ififo_wr) is reused as auto_drain (+alpha, pipelined control):
//       while it is 1, the OFIFO is popped every cycle it holds a full row
//       of psums, and the row is written to the psum SRAM at an internal
//       address counter (0, 1, 2, ... from reset). With the testbench's loop
//       order that is exactly kij*36 + nij (and itile*324 + kij*36 + nij when
//       tiled), so draining overlaps execution and needs no testbench reads.
//       core.v gives these writes priority on the psum SRAM port.
module corelet (clk, reset, inst, xmem_q, pmem_q, pmem_d, ofifo_valid, sfp_out,
                auto_wr, auto_addr);

  parameter bw      = 4;
  parameter psum_bw = 16;
  parameter col     = 8;
  parameter row     = 8;
  parameter zero_skip = 0;   // +alpha: skip MACs on zero activations (see mac_tile.v)

  input  clk;
  input  reset;
  input  [33:0] inst;
  input  [row*bw-1:0]       xmem_q;   // activation/weight SRAM read data
  input  [col*psum_bw-1:0]  pmem_q;   // psum SRAM read data
  output [col*psum_bw-1:0]  pmem_d;   // psum SRAM write data
  output ofifo_valid;
  output [col*psum_bw-1:0]  sfp_out;
  output                    auto_wr;     // auto-drain psum SRAM write this cycle
  output reg [10:0]         auto_addr;   // its address

  wire acc      = inst[33];
  wire ofifo_rd_inst = inst[6];
  wire auto_drain = inst[5];    // driven as ififo_wr in core_tb (0 = original flow)
  wire relu_bypass = inst[4];   // driven as ififo_rd in core_tb (no IFIFO here)
  wire l0_rd    = inst[3];
  wire l0_wr    = inst[2];
  wire execute  = inst[1];
  wire load     = inst[0];

  wire [row*bw-1:0]      l0_out;
  wire                   l0_full, l0_ready;
  wire [col*psum_bw-1:0] array_out;
  wire [col-1:0]         array_valid;
  wire [col*psum_bw-1:0] ofifo_out;
  wire                   ofifo_full, ofifo_ready;

  // OFIFO pop: requested by the testbench (ofifo_rd), or automatic.
  assign auto_wr = auto_drain & ofifo_valid;
  wire   ofifo_rd = ofifo_rd_inst | auto_wr;

  always @ (posedge clk) begin
    if (reset)
      auto_addr <= 11'd0;
    else if (auto_wr)
      auto_addr <= auto_addr + 11'd1;
  end

  // ---------------- L0: SRAM -> west side of the array ----------------
  l0 #(.row(row), .bw(bw)) l0_instance (
    .clk(clk),
    .reset(reset),
    .in(xmem_q),
    .out(l0_out),
    .rd(l0_rd),
    .wr(l0_wr),
    .o_full(l0_full),
    .o_ready(l0_ready)
  );

  // ---------------- 8x8 MAC array ----------------
  mac_array #(.bw(bw), .psum_bw(psum_bw), .col(col), .row(row), .zero_skip(zero_skip)) mac_array_instance (
    .clk(clk),
    .reset(reset),
    .out_s(array_out),
    .in_w(l0_out),
    .in_n({col*psum_bw{1'b0}}),   // no psum enters from the north
    .inst_w({execute, load}),
    .valid(array_valid)
  );

  // ---------------- OFIFO: array -> psum SRAM ----------------
  ofifo #(.col(col), .bw(psum_bw)) ofifo_instance (
    .clk(clk),
    .reset(reset),
    .in(array_out),
    .out(ofifo_out),
    .rd(ofifo_rd),
    .wr(array_valid),
    .o_full(ofifo_full),
    .o_ready(ofifo_ready),
    .o_valid(ofifo_valid)
  );

  // ---------------- SFU: accumulation + ReLU ----------------
  SFU #(.col(col), .psum_bw(psum_bw)) sfu_instance (
    .clk(clk),
    .reset(reset),
    .acc(acc),
    .relu_bypass(relu_bypass),
    .in(pmem_q),
    .out(sfp_out)
  );

  // Psum SRAM write data: OFIFO output while draining the OFIFO, otherwise
  // the SFU result for write-back (raw sum or ReLU, chosen by relu_bypass).
  assign pmem_d = ofifo_rd ? ofifo_out : sfp_out;

endmodule
