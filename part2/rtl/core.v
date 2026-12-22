// core (Part 2): corelet + SRAM behavioral models (not mapped onto the FPGA).
// Sized for the course frames: 8 channels x 16x16, zero-padded to 18x18 = 324 positions,
// 16x16 = 256 outputs per frame.
//
// Activation/weight memory ("xmem") is one 11-bit address space:
//   A_xmem < 1792       -> ACT_sram_1620x32 (activations, addresses 0..1619)
//        0..323    X0 high nibbles   (unsigned)
//      324..647    X0 low nibbles    (unsigned)
//      648..971    dX1 = sat4(X1-X0) (signed)
//      972..1295   dX2
//     1296..1619   dX3
//   A_xmem[10:8] = 3'b111 -> W_sram_72x32 (weights, addresses 1792..1799)
//
// Psum memory ("pmem") is PSUM_sram_15604x160 (20-bit lanes), A_pmem[13:0]:
//        0..14579  raw psums: pass*2916 + kij*324 + nij
//                  pass 0 = X0_high, 1 = X0_low, 2 = dX1, 3 = dX2, 4 = dX3
//    14580..14835  Y0 (stored once, reused for all three delta frames)
//    14836..15091  Y1
//    15092..15347  Y2
//    15348..15603  Y3
//
// inst is 39 bits (A_pmem widened to 14 bits for the bigger psum memory):
//   [38] scale16  [37] act_signed  [36] acc  [35] CEN_pmem  [34] WEN_pmem  [33:20] A_pmem
//   [19] CEN_xmem [18] WEN_xmem    [17:7] A_xmem   [6:0] unchanged from Part 1
module core (clk, inst, ofifo_valid, D_xmem, sfp_out, reset);

  parameter bw      = 4;
  parameter psum_bw = 16;
  parameter acc_bw  = 20;
  parameter col     = 8;
  parameter row     = 8;
  // +alpha: skip MACs on zero activations (see mac_tile.v). Off by default;
  // iverilog -DZERO_SKIP=1 turns it on (or set zero_skip on corelet in Quartus).
`ifndef ZERO_SKIP
  `define ZERO_SKIP 0
`endif
  parameter zero_skip = `ZERO_SKIP;

  input  clk;
  input  reset;
  input  [38:0] inst;
  input  [bw*row-1:0] D_xmem;
  output ofifo_valid;
  output [acc_bw*col-1:0] sfp_out;

  // ---------------- inst decode (SRAM fields) ----------------
  wire        CEN_pmem = inst[35];
  wire        WEN_pmem = inst[34];
  wire [13:0] A_pmem   = inst[33:20];
  wire        CEN_xmem = inst[19];
  wire        WEN_xmem = inst[18];
  wire [10:0] A_xmem   = inst[17:7];

  wire xmem_is_w = (A_xmem[10:8] == 3'b111);

  wire [bw*row-1:0]     act_q, w_q, xmem_q;
  wire [acc_bw*col-1:0] pmem_q, pmem_d;

  // ---------------- activation / weight SRAMs ----------------
  ACT_sram_1620x32 act_sram_instance (
    .CLK(clk),
    .D(D_xmem),
    .Q(act_q),
    .CEN(CEN_xmem | xmem_is_w),
    .WEN(WEN_xmem),
    .A(A_xmem)
  );

  W_sram_72x32 w_sram_instance (
    .CLK(clk),
    .D(D_xmem),
    .Q(w_q),
    .CEN(CEN_xmem | ~xmem_is_w),
    .WEN(WEN_xmem),
    .A(A_xmem[6:0])
  );

  // SRAM read data appears the cycle after the read, so remember which SRAM
  // was read and select its output then.
  reg xmem_sel_q;
  always @ (posedge clk) begin
    if (reset)
      xmem_sel_q <= 1'b0;
    else if (!CEN_xmem && WEN_xmem)
      xmem_sel_q <= xmem_is_w;
  end

  assign xmem_q = xmem_sel_q ? w_q : act_q;

  // ---------------- psum SRAM ----------------
  PSUM_sram_15604x160 #(.num(15604)) psum_sram_instance (
    .CLK(clk),
    .D(pmem_d),
    .Q(pmem_q),
    .CEN(CEN_pmem),
    .WEN(WEN_pmem),
    .A(A_pmem)
  );

  // ---------------- corelet ----------------
  corelet #(.bw(bw), .psum_bw(psum_bw), .acc_bw(acc_bw), .col(col), .row(row), .zero_skip(zero_skip)) corelet_instance (
    .clk(clk),
    .reset(reset),
    .inst(inst),
    .xmem_q(xmem_q),
    .pmem_q(pmem_q),
    .pmem_d(pmem_d),
    .ofifo_valid(ofifo_valid),
    .sfp_out(sfp_out)
  );

endmodule
