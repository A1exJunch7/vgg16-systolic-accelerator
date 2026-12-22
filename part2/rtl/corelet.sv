// corelet (Part 2): everything except the SRAMs (this is the part mapped onto the FPGA).
//
//   xmem_q (act/weight SRAM read data)
//      -> L0 (one FIFO per row, staggered read)
//      -> 8x8 mac_array (weights and activations enter from the west)
//      -> OFIFO (one FIFO per column, psum_bw = 16)
//      -> sign-extend 16 -> acc_bw -> pmem_d -> psum SRAM
//   psum SRAM read data (pmem_q) -> SFU (accumulate, x16 scale, ReLU) -> sfp_out
//                                                                  -> pmem_d (write-back)
//
// inst bit map (39 bits; A_pmem widened to 14 bits for the 16x16-frame psum memory):
//   [38] scale16    (Part 2) SFU term = in x16; high for the X0 high-nibble psums
//   [37] act_signed (Part 2) 0 = unsigned activation (X0 nibbles), 1 = signed (dX)
//   [36] acc       [35] CEN_pmem  [34] WEN_pmem  [33:20] A_pmem
//   [19] CEN_xmem  [18] WEN_xmem  [17:7] A_xmem
//   [6] ofifo_rd   [5] ififo_wr   [4] ififo_rd
//   [3] l0_rd      [2] l0_wr      [1] execute    [0] load
// The SRAM control fields are decoded in core.v; corelet uses the rest.
//
// This project has no IFIFO, so the two IFIFO bits are spare:
//   [4] (core_tb: ififo_rd) is reused as relu_bypass for the SFU.
//       0 = sfp_out is ReLU(sum) (default), 1 = sfp_out is the raw sum.
//   [5] (core_tb: ififo_wr) is unused.
module corelet (clk, reset, inst, xmem_q, pmem_q, pmem_d, ofifo_valid, sfp_out);

  parameter bw      = 4;
  parameter psum_bw = 16;   // array / OFIFO psum width
  parameter acc_bw  = 20;   // psum SRAM lane / SFU accumulator width
  parameter col     = 8;
  parameter row     = 8;
  parameter zero_skip = 0;   // +alpha: skip MACs on zero activations (see mac_tile.v)

  input  clk;
  input  reset;
  input  [38:0] inst;
  input  [row*bw-1:0]      xmem_q;   // activation/weight SRAM read data
  input  [col*acc_bw-1:0]  pmem_q;   // psum SRAM read data
  output [col*acc_bw-1:0]  pmem_d;   // psum SRAM write data
  output ofifo_valid;
  output [col*acc_bw-1:0]  sfp_out;

  wire scale16     = inst[38];
  wire act_signed  = inst[37];
  wire acc         = inst[36];
  wire ofifo_rd    = inst[6];
  wire relu_bypass = inst[4];   // driven as ififo_rd in core_tb (no IFIFO here)
  wire l0_rd       = inst[3];
  wire l0_wr       = inst[2];
  wire execute     = inst[1];
  wire load        = inst[0];

  wire [row*bw-1:0]      l0_out;
  wire                   l0_full, l0_ready;
  wire [col*psum_bw-1:0] array_out;
  wire [col-1:0]         array_valid;
  wire [col*psum_bw-1:0] ofifo_out;
  wire [col*acc_bw-1:0]  ofifo_out_ext;
  wire                   ofifo_full, ofifo_ready;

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
    .valid(array_valid),
    .act_signed(act_signed)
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

  // Sign-extend each 16-bit psum lane to acc_bw before it goes to the psum SRAM.
  genvar i;
  generate
    for (i=0; i<col; i=i+1) begin : sext
      assign ofifo_out_ext[acc_bw*(i+1)-1 : acc_bw*i] =
        {{(acc_bw-psum_bw){ofifo_out[psum_bw*(i+1)-1]}}, ofifo_out[psum_bw*(i+1)-1 : psum_bw*i]};
    end
  endgenerate

  // ---------------- SFU: accumulation + x16 scale + ReLU ----------------
  SFU #(.col(col), .acc_bw(acc_bw)) sfu_instance (
    .clk(clk),
    .reset(reset),
    .acc(acc),
    .scale16(scale16),
    .relu_bypass(relu_bypass),
    .in(pmem_q),
    .out(sfp_out)
  );

  // Psum SRAM write data: OFIFO output while draining the OFIFO, otherwise
  // the SFU result for write-back (Y0 / Yi raw sums, or ReLU).
  assign pmem_d = ofifo_rd ? ofifo_out_ext : sfp_out;

endmodule
