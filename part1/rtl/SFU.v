// Special Function Unit: accumulation over kij + ReLU, one lane per column.
//
// Accumulation protocol (matches core_tb.v):
//   The testbench reads the psum SRAM one address per cycle and holds `acc`
//   high while the read data (`in`) is valid. The first cycle of an `acc`
//   burst loads `in` into the accumulator; later cycles add to it. A new burst
//   therefore starts a fresh sum without needing a reset.
//
// Output: `out` is combinational. It is valid the cycle after the last `acc`
// cycle and holds until the next burst starts. corelet can write it back to
// the psum SRAM.
//   relu_bypass = 0 -> out = ReLU(accumulator)   (default)
//   relu_bypass = 1 -> out = accumulator (raw sum, can be negative)
// The accumulator is not affected by relu_bypass, so one accumulated pixel can
// be written back twice: once raw (relu_bypass=1), once after ReLU (relu_bypass=0).
module SFU (clk, reset, acc, relu_bypass, in, out);

  parameter col     = 8;
  parameter psum_bw = 16;

  input  clk;
  input  reset;
  input  acc;
  input  relu_bypass;
  input  [col*psum_bw-1:0] in;
  output [col*psum_bw-1:0] out;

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
      wire signed [psum_bw-1:0] in_c;
      reg  signed [psum_bw-1:0] sum_q;

      assign in_c = in[psum_bw*(i+1)-1 : psum_bw*i];

      always @ (posedge clk) begin
        if (reset)
          sum_q <= {psum_bw{1'b0}};
        else if (acc)
          sum_q <= acc_d ? (sum_q + in_c) : in_c;
      end

      // ReLU (skipped when relu_bypass is high)
      assign out[psum_bw*(i+1)-1 : psum_bw*i] =
          (sum_q[psum_bw-1] && !relu_bypass) ? {psum_bw{1'b0}} : sum_q;
    end
  endgenerate

endmodule
