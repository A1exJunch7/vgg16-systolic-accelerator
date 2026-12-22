// Special Function Unit: accumulation over kij + ReLU, one lane per column.
//
// Accumulation protocol (unchanged from Part 1, matches core_tb.v):
//   The testbench reads the psum SRAM one address per cycle and holds `acc`
//   high while the read data (`in`) is valid. The first cycle of an `acc`
//   burst loads the term into the accumulator; later cycles add to it.
//
// Part 2 additions:
//   * Lanes are acc_bw wide (default 20). Y0 = W x X0 at full 8-bit precision
//     reaches ~147k, which overflows 16 bits.
//   * scale16: when high, the term is in <<< 4 (x16) instead of in. Driven with
//     the same timing as `acc`, so it marks which read data gets scaled.
//       Y0 burst (18 reads): 9 high-nibble psums with scale16=1,
//                            then 9 low-nibble psums with scale16=0
//                            -> Y0 = 16*(W x X0_high) + (W x X0_low)
//       Yi burst (10 reads): stored Y0 first, then the 9 delta psums (scale16=0)
//                            -> Yi = Y0 + W x dXi
//     So the reconstruction add is the same accumulator, with no extra adder.
//
// Output: `out` is combinational, valid the cycle after the last `acc` cycle.
//   relu_bypass = 0 -> out = ReLU(accumulator)
//   relu_bypass = 1 -> out = accumulator (raw sum; Part 2 uses this)
module SFU (clk, reset, acc, scale16, relu_bypass, in, out);

  parameter col     = 8;
  parameter acc_bw  = 20;

  input  clk;
  input  reset;
  input  acc;
  input  scale16;
  input  relu_bypass;
  input  [col*acc_bw-1:0] in;
  output [col*acc_bw-1:0] out;

  reg acc_d;   // acc delayed one cycle; acc & ~acc_d marks the first cycle of a burst

  always @ (posedge clk) begin
    if (reset)
      acc_d <= 1'b0;
    else
      acc_d <= acc;
  end

  genvar i;
  generate
    for (i=0; i<col; i=i+1) begin : col_num
      wire signed [acc_bw-1:0] in_c = in[acc_bw*(i+1)-1 : acc_bw*i];
      wire signed [acc_bw-1:0] term = scale16 ? (in_c <<< 4) : in_c;
      reg  signed [acc_bw-1:0] sum_q;

      always @ (posedge clk) begin
        if (reset)
          sum_q <= {acc_bw{1'b0}};
        else if (acc)
          sum_q <= acc_d ? (sum_q + term) : term;
      end

      // ReLU (skipped when relu_bypass is high)
      assign out[acc_bw*(i+1)-1 : acc_bw*i] =
          (sum_q[acc_bw-1] && !relu_bypass) ? {acc_bw{1'b0}} : sum_q;
    end
  endgenerate

endmodule
