// N x N output-stationary systolic array. PE(i,j) accumulates C[i][j].
//
// Inputs are fed unskewed (a_in[i] = A[i][t], b_in[j] = B[t][j] on cycle t);
// row i and column j are delayed by i and j cycles here.
// Result is valid K + 2N - 2 cycles after the first input.
//
// a_in[i*8 +: 8] -> row i,  b_in[j*8 +: 8] -> column j,
// c_out[(i*N + j)*32 +: 32] = C[i][j]
module systolic_array #(
    parameter int N = 4
) (
    input  logic              clk,
    input  logic              rst,
    input  logic              clear,
    input  logic [N*8-1:0]    a_in,
    input  logic [N*8-1:0]    b_in,
    output logic [N*N*32-1:0] c_out
);
    logic [7:0] a_skewed [N];
    logic [7:0] b_skewed [N];

    for (genvar i = 0; i < N; i++) begin : g_skew
        shift_reg #(.WIDTH(8), .DEPTH(i)) u_skew_a (
            .clk (clk),
            .rst (rst),
            .d   (a_in[i*8 +: 8]),
            .q   (a_skewed[i])
        );
        shift_reg #(.WIDTH(8), .DEPTH(i)) u_skew_b (
            .clk (clk),
            .rst (rst),
            .d   (b_in[i*8 +: 8]),
            .q   (b_skewed[i])
        );
    end

    // a_link[i][j] / b_link[i][j]: values entering PE(i,j) from the left / top
    logic [7:0] a_link [N][N+1];
    logic [7:0] b_link [N+1][N];

    for (genvar i = 0; i < N; i++) begin : g_row
        assign a_link[i][0] = a_skewed[i];
        assign b_link[0][i] = b_skewed[i];

        for (genvar j = 0; j < N; j++) begin : g_col
            pe u_pe (
                .clk   (clk),
                .rst   (rst),
                .clear (clear),
                .a_in  (a_link[i][j]),
                .b_in  (b_link[i][j]),
                .a_out (a_link[i][j+1]),
                .b_out (b_link[i+1][j]),
                .acc   (c_out[(i*N + j)*32 +: 32])
            );
        end
    end
endmodule
