// DEPTH-stage delay line. DEPTH = 0 is a wire.
module pipe_stage #(
    parameter int WIDTH = 8
) (
    input  logic             clk,
    input  logic             rst,
    input  logic [WIDTH-1:0] d,
    output logic [WIDTH-1:0] q
);
    always_ff @(posedge clk) begin
        if (rst) q <= '0;
        else     q <= d;
    end
endmodule

module shift_reg #(
    parameter int WIDTH = 8,
    parameter int DEPTH = 4
) (
    input  logic             clk,
    input  logic             rst,
    input  logic [WIDTH-1:0] d,
    output logic [WIDTH-1:0] q
);
    logic [WIDTH-1:0] link [DEPTH+1];

    assign link[0] = d;

    for (genvar i = 0; i < DEPTH; i++) begin : g_stage
        pipe_stage #(.WIDTH(WIDTH)) u_stage (
            .clk (clk),
            .rst (rst),
            .d   (link[i]),
            .q   (link[i+1])
        );
    end

    assign q = link[DEPTH];
endmodule
