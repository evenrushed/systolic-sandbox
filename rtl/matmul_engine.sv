// Tiled C = A x B on an N x N systolic array, for m x k @ k x p up to MAX_DIM.
//
// Per output tile: CLEAR (1) -> FEED (k) -> DRAIN (2N-2) -> WRITE (1) = k + 2N cycles.
// Rows/cols past m or p are fed zeros and not written back.
// Address of (row, col) = row * MAX_DIM + col. MAX_DIM must be a power of two.
module matmul_engine #(
    parameter int N       = 8,
    parameter int MAX_DIM = 64
) (
    input  logic                            clk,
    input  logic                            rst,

    input  logic                            a_we,
    input  logic [2*$clog2(MAX_DIM)-1:0]    a_waddr,
    input  logic [7:0]                      a_wdata,
    input  logic                            b_we,
    input  logic [2*$clog2(MAX_DIM)-1:0]    b_waddr,
    input  logic [7:0]                      b_wdata,

    input  logic [2*$clog2(MAX_DIM)-1:0]    c_raddr,
    output logic [31:0]                     c_rdata,

    input  logic [$clog2(MAX_DIM):0]        m,
    input  logic [$clog2(MAX_DIM):0]        k,
    input  logic [$clog2(MAX_DIM):0]        p,
    input  logic                            start,
    output logic                            busy,
    output logic                            done,
    output logic [31:0]                     cycle_count
);
    localparam int DW        = $clog2(MAX_DIM) + 1;
    localparam int DRAIN_LEN = 2 * N - 2;

    logic [7:0]  a_mem [MAX_DIM*MAX_DIM];
    logic [7:0]  b_mem [MAX_DIM*MAX_DIM];
    logic [31:0] c_mem [MAX_DIM*MAX_DIM];

    always_ff @(posedge clk) begin
        if (a_we) a_mem[a_waddr] <= a_wdata;
        if (b_we) b_mem[b_waddr] <= b_wdata;
    end

    assign c_rdata = c_mem[c_raddr];

    typedef enum logic [2:0] {IDLE, CLEAR, FEED, DRAIN, WRITE} state_t;
    state_t state;

    logic [DW-1:0] ti, tj;   // top-left corner of the current tile
    logic [DW-1:0] t;        // feed step, 0..k-1
    logic [DW:0]   cnt;

    assign busy = (state != IDLE);

    always_ff @(posedge clk) begin
        done <= 1'b0;
        if (rst) begin
            state       <= IDLE;
            ti          <= '0;
            tj          <= '0;
            t           <= '0;
            cnt         <= '0;
            cycle_count <= '0;
        end else begin
            if (state != IDLE) cycle_count <= cycle_count + 1;

            case (state)
                IDLE: if (start) begin
                    ti          <= '0;
                    tj          <= '0;
                    cycle_count <= '0;
                    state       <= CLEAR;
                end

                CLEAR: begin
                    t     <= '0;
                    state <= FEED;
                end

                FEED: if (t == k - 1) begin
                    cnt   <= '0;
                    state <= (DRAIN_LEN == 0) ? WRITE : DRAIN;
                end else begin
                    t <= t + 1'b1;
                end

                DRAIN: if (cnt == DRAIN_LEN - 1) state <= WRITE;
                       else                     cnt   <= cnt + 1'b1;

                WRITE: begin
                    if (tj + N < p) begin
                        tj    <= tj + N;
                        state <= CLEAR;
                    end else if (ti + N < m) begin
                        ti    <= ti + N;
                        tj    <= '0;
                        state <= CLEAR;
                    end else begin
                        state <= IDLE;
                        done  <= 1'b1;
                    end
                end

                default: state <= IDLE;
            endcase
        end
    end

    logic [N*8-1:0]    a_feed;
    logic [N*8-1:0]    b_feed;
    logic [N*N*32-1:0] c_tile;

    // Per-row assigns rather than an always_comb loop: Icarus makes the loop
    // sensitive to every memory word, and compile time explodes at large MAX_DIM.
    logic feeding;
    assign feeding = (state == FEED);

    for (genvar i = 0; i < N; i++) begin : g_feed
        assign a_feed[i*8 +: 8] = (feeding && ti + i < m) ? a_mem[(ti + i) * MAX_DIM + t] : 8'd0;
        assign b_feed[i*8 +: 8] = (feeding && tj + i < p) ? b_mem[t * MAX_DIM + (tj + i)] : 8'd0;
    end

    systolic_array #(.N(N)) u_array (
        .clk   (clk),
        .rst   (rst),
        .clear (state == CLEAR),
        .a_in  (a_feed),
        .b_in  (b_feed),
        .c_out (c_tile)
    );

    always_ff @(posedge clk) begin
        if (state == WRITE) begin
            for (int i = 0; i < N; i++)
                for (int j = 0; j < N; j++)
                    if (ti + i < m && tj + j < p)
                        c_mem[(ti + i) * MAX_DIM + (tj + j)] <= c_tile[(i*N + j)*32 +: 32];
        end
    end
endmodule
