// GATE-LEVEL SIM ONLY: copy of rtl/core.v with the corelet parameter override removed,
// because the post-fit netlist (corelet.vo) has no parameters. Regenerate with:
//   sed 's/corelet #(.*) corelet_instance (/corelet corelet_instance (/' rtl/core.v > tb/core_gl.v
// core: corelet + SRAM behavioral models (not mapped onto the FPGA).
//
// Activation/weight memory ("xmem") is one 11-bit address space, as in core_tb.v:
//   A_xmem[10] = 0 -> ACT_sram_36x32  144 words (activations, address = itile*36 + nij)
//   A_xmem[10] = 1 -> W_sram_72x32     72 words (weights, addresses 1024..1095)
//
// Psum memory ("pmem") is OP_sram_16x128, addressed by A_pmem[10:0], 1424 words.
// The SRAM does not care about the layout; these are the conventions the
// testbench uses:
//   Untiled (8x8 layer):
//       0..323   raw psums from the OFIFO       (kij*36 + nij)
//     324..339   accumulated sums, before ReLU  (written with relu_bypass = 1)
//     340..355   outputs after ReLU             (written with relu_bypass = 0)
//   Tiled (32x32 layer, 4 input x 4 output tiles), reused for each output tile:
//       0..1295  raw psums                      (itile*324 + kij*36 + nij)
//   1296..1359   accumulated sums, before ReLU  (1296 + otile*16 + onij)
//   1360..1423   outputs after ReLU             (1360 + otile*16 + onij)
module core (clk, inst, ofifo_valid, D_xmem, sfp_out, reset);

  parameter bw      = 4;
  parameter psum_bw = 16;
  parameter col     = 8;
  parameter row     = 8;
  // +alpha: skip MACs on zero activations (see mac_tile.v). Off by default so
  // baseline and +alpha builds come from the same files; turn it on with
  // iverilog -DZERO_SKIP=1 (or set the parameter on corelet in Quartus).
`ifndef ZERO_SKIP
  `define ZERO_SKIP 0
`endif
  parameter zero_skip = `ZERO_SKIP;

  input  clk;
  input  reset;
  input  [33:0] inst;
  input  [bw*row-1:0] D_xmem;
  output ofifo_valid;
  output [psum_bw*col-1:0] sfp_out;

  // ---------------- inst decode (SRAM fields) ----------------
  wire        CEN_pmem = inst[32];
  wire        WEN_pmem = inst[31];
  wire [10:0] A_pmem   = inst[30:20];
  wire        CEN_xmem = inst[19];
  wire        WEN_xmem = inst[18];
  wire [10:0] A_xmem   = inst[17:7];

  wire xmem_is_w = A_xmem[10];

  wire [bw*row-1:0]      act_q, w_q, xmem_q;
  wire [psum_bw*col-1:0] pmem_q, pmem_d;

  // ---------------- activation / weight SRAMs ----------------
  ACT_sram_36x32 #(.num(144)) act_sram_instance (
    .CLK(clk),
    .D(D_xmem),
    .Q(act_q),
    .CEN(CEN_xmem | xmem_is_w),
    .WEN(WEN_xmem),
    .A(A_xmem[7:0])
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
  // +alpha (pipelined control): with auto_drain (inst[5]) on, corelet writes
  // OFIFO rows here by itself during execution; those writes take the port.
  wire        auto_wr;
  wire [10:0] auto_addr;
  wire        CEN_p = auto_wr ? 1'b0      : CEN_pmem;
  wire        WEN_p = auto_wr ? 1'b0      : WEN_pmem;
  wire [10:0] A_p   = auto_wr ? auto_addr : A_pmem;

  OP_sram_16x128 #(.num(1424)) psum_sram_instance (
    .CLK(clk),
    .D(pmem_d),
    .Q(pmem_q),
    .CEN(CEN_p),
    .WEN(WEN_p),
    .A(A_p)
  );

  // ---------------- corelet ----------------
  corelet corelet_instance (
    .clk(clk),
    .reset(reset),
    .inst(inst),
    .xmem_q(xmem_q),
    .pmem_q(pmem_q),
    .pmem_d(pmem_d),
    .ofifo_valid(ofifo_valid),
    .sfp_out(sfp_out),
    .auto_wr(auto_wr),
    .auto_addr(auto_addr)
  );

endmodule
