// Generic workload testbench: reads tiles of (A: MxK, B: KxN) int16 operands from a hex file
// (+tiles=<file>, +ntiles=<n>, +out=<csv>), runs all 4 dataflows on each tile, checks vs reference matmul.
// Compile with -P tb_workload.<param> overrides or via run_workloads.py which passes hardware params.
`timescale 1ns/1ps
module tb_workload;
    parameter MAXM=16, MAXK=32, MAXN=32, DW=16, ACC=40;
    parameter NROWS=4, KT=16, RA=4, CB=4, NMUL=16, W=2;
    reg clk = 0, rst = 1, start = 0; reg [1:0] mode = 0;
    reg [15:0] M = MAXM, K = MAXK, N = MAXN;
    reg [MAXM*MAXK*DW-1:0] A_flat; reg [MAXK*MAXN*DW-1:0] B_flat;
    wire busy, done; wire [MAXM*MAXN*ACC-1:0] C_flat;
    wire [31:0] cyc_total, cnt_macs, cnt_engine_cyc, cnt_brows, cnt_bnnz;
    always #5 clk = ~clk;
    trapezoid_top #(MAXM,MAXK,MAXN,DW,ACC,NROWS,KT,RA,CB,NMUL,W) dut (
        .clk(clk), .rst(rst), .start(start), .mode(mode), .M(M), .K(K), .N(N),
        .A_flat(A_flat), .B_flat(B_flat), .busy(busy), .done(done), .C_flat(C_flat),
        .cyc_total(cyc_total), .cnt_macs(cnt_macs), .cnt_engine_cyc(cnt_engine_cyc),
        .cnt_brows(cnt_brows), .cnt_bnnz(cnt_bnnz));

    localparam TW = MAXM*MAXK + MAXK*MAXN;
    reg [15:0] mem [0:(1<<22)-1];
    integer Am [0:MAXM-1][0:MAXK-1], Bm [0:MAXK-1][0:MAXN-1];
    integer t, ntiles, i, j, kk, m_i, errs, tot_errs = 0, eff, ref_c, got, fd, nzA, nzB;
    reg [2047:0] tfile, ofile;
    string mname [0:3];
    initial begin
        mname[0]="DENSE"; mname[1]="TRIP"; mname[2]="TRGT"; mname[3]="TRGS";
        if (!$value$plusargs("tiles=%s", tfile)) begin $display("need +tiles"); $finish; end
        if (!$value$plusargs("ntiles=%d", ntiles)) begin $display("need +ntiles"); $finish; end
        if (!$value$plusargs("out=%s", ofile)) begin $display("need +out"); $finish; end
        $readmemh(tfile, mem);
        fd = $fopen(ofile, "w");
        $fdisplay(fd, "tile,mode,cycles,issued_macs,eff_macs,b_nnz_streamed,nnzA,nnzB,ok");
        repeat (3) @(negedge clk);
        for (t = 0; t < ntiles; t = t + 1) begin
            nzA = 0; nzB = 0;
            for (i=0;i<MAXM;i=i+1) for (j=0;j<MAXK;j=j+1) begin
                Am[i][j] = $signed(mem[t*TW + i*MAXK + j]);
                A_flat[(i*MAXK+j)*DW +: DW] = mem[t*TW + i*MAXK + j];
                if (Am[i][j] != 0) nzA = nzA + 1;
            end
            for (i=0;i<MAXK;i=i+1) for (j=0;j<MAXN;j=j+1) begin
                Bm[i][j] = $signed(mem[t*TW + MAXM*MAXK + i*MAXN + j]);
                B_flat[(i*MAXN+j)*DW +: DW] = mem[t*TW + MAXM*MAXK + i*MAXN + j];
                if (Bm[i][j] != 0) nzB = nzB + 1;
            end
            eff = 0;
            for (i=0;i<MAXM;i=i+1) for (j=0;j<MAXN;j=j+1) for (kk=0;kk<MAXK;kk=kk+1)
                if (Am[i][kk] != 0 && Bm[kk][j] != 0) eff = eff + 1;
            for (m_i = 0; m_i < 4; m_i = m_i + 1) begin
                mode = m_i;
                rst = 1; repeat (2) @(negedge clk); rst = 0; @(negedge clk);
                start = 1; @(negedge clk); start = 0;
                wait (done); @(negedge clk);
                errs = 0;
                for (i=0;i<MAXM;i=i+1) for (j=0;j<MAXN;j=j+1) begin
                    ref_c = 0;
                    for (kk=0;kk<MAXK;kk=kk+1) ref_c = ref_c + Am[i][kk]*Bm[kk][j];
                    got = $signed(C_flat[(i*MAXN+j)*ACC +: ACC]);
                    if (got !== ref_c) errs = errs + 1;
                end
                tot_errs = tot_errs + errs;
                $fdisplay(fd, "%0d,%0s,%0d,%0d,%0d,%0d,%0d,%0d,%0d", t, mname[m_i], cyc_total, cnt_macs, eff, cnt_bnnz, nzA, nzB, errs==0);
            end
        end
        $fclose(fd);
        if (tot_errs == 0) $display("TB_WORKLOAD PASS (%0d tiles)", ntiles); else $display("TB_WORKLOAD FAIL (%0d errors)", tot_errs);
        $finish;
    end
    initial begin #4000000000; $display("TIMEOUT"); $finish; end
endmodule
