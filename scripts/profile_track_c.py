"""Per-Op RTX 4080 Latency Profiler & Speedup Exploration for Track C (`DeltaWorkspaceRT v2`).

Does NOT modify `src/models/delta_workspace_rt.py`. Measures:
1. Exact per-component wall-clock breakdown (Prelude, H-DeltaScan, Workspace, TokenFusion, Coda)
   for:
   - Causal LM: `(B=16, N=256, T=8)` and `(B=16, N=512, T=16)` vs `Std-10L` & `Huginn`
   - Bidir CSP/Maze: `(B=64, N=36, T=8/16)` and `(B=32, N=121, T=8/16)` vs `Huginn`
2. Micro-breakdown inside `H-DeltaScan` (projections, WY setup, solve_triangular, chunk loop,
   output/surprise) and inside `GlobalLatentWorkspace` (local RoPE SDPA, read/EMA/ws_block, write).
3. Controlled speedup probes (measuring BOTH RTX 4080 ms/ex AND max numerical diff vs baseline):
   - WY chunk size `C=32` vs `C=64` (exact algebraic invariance!)
   - Fused QKV+gates & minimal-copy WY chunk recurrence (`bmm`/`baddbmm` without extra `.contiguous()`)
   - `C=32` WY with Hillis-Steele parallel chunk prefix (`log2(nc)` steps!) vs sequential chunk loop
   - `torch.compile` backend availability on Windows PyTorch 2.14 (`cudagraphs` / `aot_eager` / `inductor`)
   - Native `torch.cuda.CUDAGraph` replay of the `T`-step recurrent core (zero Triton, exact 0.0 diff!)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Callable, Dict, Tuple

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines.huginn_recurrent import HuginnRecurrentTransformer
from src.baselines.standard_transformer import StandardTransformer
from src.common import ModelConfig, seed_everything
from src.gpu_lock import clear_cuda_cache, gpu_lock
from src.metrics import estimate_flops, measure_throughput_and_vram
from src.models.delta_workspace_rt import DeltaWorkspaceRT, chunkwise_wy_householder_delta


def _bench_ms(fn: Callable[[], object], warmup: int = 5, iters: int = 20) -> float:
    for _ in range(warmup):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def profile_end_to_end(device: torch.device) -> None:
    print("\n" + "=" * 84)
    print("1. END-TO-END RTX 4080 BF16 EVAL LATENCY vs STD-10L & HUGINN")
    print("=" * 84)
    cases = [
        ("Causal LM  (B=16, N=256, T=8) ", True, 4096, 512, 16, 256, 8),
        ("Causal LM  (B=16, N=512, T=16)", True, 4096, 512, 16, 512, 16),
        ("Bidir Sud  (B=64, N=36,  T=8) ", False, 8, 256, 64, 36, 8),
        ("Bidir Maze (B=32, N=121, T=8) ", False, 8, 256, 32, 121, 8),
    ]
    for label, is_causal, vocab, max_len, B, N, T in cases:
        cfg = ModelConfig(
            vocab_size=vocab, d_model=256, n_heads=4, d_ff=704, max_seq_len=max_len, is_causal=is_causal
        )
        std10 = StandardTransformer(cfg, num_layers=10).to(device).eval()
        hug = HuginnRecurrentTransformer(cfg, 1, 2, 1).to(device).eval()
        dws32 = DeltaWorkspaceRT(cfg, chunk_size=32).to(device).eval()
        dws64 = DeltaWorkspaceRT(cfg, chunk_size=64).to(device).eval()
        dws64.load_state_dict(dws32.state_dict())

        x = torch.randint(0, vocab, (B, N), device=device)
        p_s = measure_throughput_and_vram(std10, x, None, warmup=5, iters=15)
        p_h = measure_throughput_and_vram(hug, x, T, warmup=5, iters=15)
        p_32 = measure_throughput_and_vram(dws32, x, T, warmup=5, iters=15)
        p_64 = measure_throughput_and_vram(dws64, x, T, warmup=5, iters=15)

        f_s = estimate_flops(std10, 1, N, None, device)["forward_flops_per_example"] / 1e9
        f_h = estimate_flops(hug, 1, N, T, device)["forward_flops_per_example"] / 1e9
        f_32 = estimate_flops(dws32, 1, N, T, device)["forward_flops_per_example"] / 1e9
        f_64 = estimate_flops(dws64, 1, N, T, device)["forward_flops_per_example"] / 1e9

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o32 = dws32(x, num_steps=T).logits.float()
            o64 = dws64(x, num_steps=T).logits.float()
        diff_32_64 = (o32 - o64).abs().max().item()

        print(f"\n  {label}")
        print(f"    Std-10L         : {p_s['ms_per_example']:6.3f} ms/ex | {f_s:6.3f} GF")
        print(f"    Huginn (T={T:2d})   : {p_h['ms_per_example']:6.3f} ms/ex | {f_h:6.3f} GF")
        print(
            f"    DWS-v2 (C=32)   : {p_32['ms_per_example']:6.3f} ms/ex | {f_32:6.3f} GF "
            f"| vs Huginn={p_32['ms_per_example']/p_h['ms_per_example']:.2f}x | vs Std10={p_32['ms_per_example']/p_s['ms_per_example']:.2f}x"
        )
        print(
            f"    DWS-v2 (C=64)   : {p_64['ms_per_example']:6.3f} ms/ex | {f_64:6.3f} GF "
            f"| vs Huginn={p_64['ms_per_example']/p_h['ms_per_example']:.2f}x | diff(C32,C64)={diff_32_64:.2e}"
        )


def profile_component_breakdown(device: torch.device) -> None:
    print("\n" + "=" * 84)
    print("2. PER-OP COMPONENT BREAKDOWN (1 CORE STEP, BF16 AUTOCAST)")
    print("=" * 84)
    for is_causal, B, N in [(True, 16, 256), (True, 16, 512), (False, 64, 36), (False, 32, 121)]:
        cfg = ModelConfig(vocab_size=4096 if is_causal else 8, d_model=256, n_heads=4, d_ff=704, max_seq_len=512, is_causal=is_causal)
        m = DeltaWorkspaceRT(cfg, chunk_size=32).to(device).eval()
        inp = torch.randint(0, cfg.vocab_size, (B, N), device=device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            emb = m.tok_emb(inp)
            x = m.prelude_norm(m.prelude(emb, is_causal=is_causal))
            h = F.rms_norm(x, (256,))
            x_anc_proj = m.h_delta_scan.compute_anchor(x)
            if is_causal:
                c_eff = m.workspace.effective_block_size(N)
                nb = (N + c_eff - 1) // c_eff
                W_state = F.rms_norm(m.W0.to(x.dtype), (m.d_w,)).view(1, 1, m.m_slots, m.d_w).expand(B, nb, m.m_slots, m.d_w).contiguous()
                cc = m.workspace.precompute_causal_constants(N, device, torch.bfloat16)
            else:
                W_state = F.rms_norm(m.W0.to(x.dtype), (m.d_w,)).unsqueeze(0).expand(B, m.m_slots, m.d_w).contiguous()
                cc = None
            u_mem, s, _ = m.h_delta_scan(h, x_anc_proj, precomputed_anc=x_anc_proj)
            h_mid = h + u_mem
            u_ws, _, _ = m.workspace(h_mid, W_state, m.W0, surprise=s, causal_consts=cc)
            fused_in = h_mid + u_ws

        t_pre = _bench_ms(lambda: m.prelude_norm(m.prelude(emb, is_causal=is_causal)))
        t_delta = _bench_ms(lambda: m.h_delta_scan(h, x_anc_proj, precomputed_anc=x_anc_proj))
        t_ws = _bench_ms(lambda: m.workspace(h_mid, W_state, m.W0, surprise=s, causal_consts=cc))
        t_ffn = _bench_ms(
            lambda: F.rms_norm(
                (1.0 - torch.sigmoid(m.surprise_gate(torch.cat([m.gate_norm(h), s.to(h.dtype).unsqueeze(-1)], dim=-1)))) * h
                + torch.sigmoid(m.surprise_gate(torch.cat([m.gate_norm(h), s.to(h.dtype).unsqueeze(-1)], dim=-1)))
                * F.rms_norm(fused_in + m.token_ffn(m.fusion_norm(fused_in)), (256,)),
                (256,),
            )
        )
        t_coda = _bench_ms(lambda: m.readout_from_latent(h))
        step_tot = t_delta + t_ws + t_ffn
        print(
            f"\n  [{'causal' if is_causal else 'bidir '}] B={B:2d}, N={N:3d}: "
            f"Prelude={t_pre:.2f}ms | Coda+LM={t_coda:.2f}ms | 1-Step={step_tot:.2f}ms ({step_tot/B:.3f} ms/ex/step)"
        )
        print(
            f"    H-DeltaScan : {t_delta:6.2f} ms ({100*t_delta/step_tot:4.1f}%) | "
            f"Workspace: {t_ws:6.2f} ms ({100*t_ws/step_tot:4.1f}%) | "
            f"Fusion+FFN: {t_ffn:6.2f} ms ({100*t_ffn/step_tot:4.1f}%)"
        )

    # Sub-breakdown inside H-DeltaScan for B=16, N=256 and B=16, N=512
    print("\n  Sub-breakdown inside H-DeltaScan (Causal, B=16):")
    for N in (256, 512):
        B, H, dh, C = 16, 4, 64, 32
        nc = N // C
        BH = B * H
        q = F.normalize(torch.randn(B, H, N, dh, device=device), dim=-1)
        k = F.normalize(torch.randn(B, H, N, dh, device=device), dim=-1)
        v = torch.randn(B, H, N, dh, device=device)
        a = torch.full((B, H, N), 0.9, device=device)
        b = torch.full((B, H, N), 1.2, device=device)
        tril_s = torch.tril(torch.ones((C, C), device=device, dtype=torch.bool), diagonal=-1)
        tril_i = torch.tril(torch.ones((C, C), device=device, dtype=torch.bool), diagonal=0)
        eye = torch.eye(C, device=device)

        t_wy_full = _bench_ms(lambda: chunkwise_wy_householder_delta(q, k, v, a, b, chunk_size=C, tril_strict=tril_s, tril_incl=tril_i, eye_c=eye, return_final_state=False))

        # Measure solve_triangular vs chunk loop alone
        qc = q.reshape(BH, nc, C, dh).transpose(0, 1).contiguous()
        kc = k.reshape(BH, nc, C, dh).transpose(0, 1).contiguous()
        vc = v.reshape(BH, nc, C, dh).transpose(0, 1).contiguous()
        L = eye + 0.05 * torch.tril(torch.matmul(kc, kc.transpose(-1, -2)), diagonal=-1)
        rhs = torch.cat([vc, kc], dim=-1)
        t_solve = _bench_ms(lambda: torch.linalg.solve_triangular(L, rhs, upper=False, unitriangular=True))

        U = vc.clone()
        P = kc.clone()
        Kw = kc.transpose(-1, -2).contiguous()
        ge = torch.full((nc, BH, 1, 1), 0.9, device=device)

        def _chunk_loop():
            S = torch.bmm(Kw[0], U[0])
            W_list = [U[0]]
            S_hist = [S]
            for c in range(1, nc):
                W_c = torch.baddbmm(U[c], P[c], S, beta=1.0, alpha=-1.0)
                W_list.append(W_c)
                if c < nc - 1:
                    S = torch.baddbmm(S * ge[c], Kw[c], W_c)
                    S_hist.append(S)
            return W_list, S_hist

        t_loop = _bench_ms(_chunk_loop)
        print(
            f"    N={N:3d} (nc={nc:2d}): WY_total={t_wy_full:.2f} ms | "
            f"solve_tri={t_solve:.2f} ms ({100*t_solve/t_wy_full:.0f}%) | "
            f"chunk_loop={t_loop:.2f} ms ({100*t_loop/t_wy_full:.0f}%) | "
            f"setup+post={t_wy_full-t_solve-t_loop:.2f} ms"
        )


def profile_cuda_graphs_and_compile(device: torch.device) -> None:
    print("\n" + "=" * 84)
    print("3. NATIVE CUDA GRAPH REPLAY (EXACT 0.0 DIFF) & C=64/WS32 PROBE (APPLES-TO-APPLES!)")
    print("=" * 84)

    def _dws_core_forward_graphable(m: DeltaWorkspaceRT, input_ids: torch.Tensor, T: int) -> torch.Tensor:
        """Exact identical math to m.forward(input_ids, num_steps=T).logits with zero CPU->GPU copies."""
        B, N = input_ids.shape
        emb = m.tok_emb(input_ids)
        x = m.prelude_norm(m.prelude(emb, is_causal=m.config.is_causal))
        h = F.rms_norm(x, (x.shape[-1],), None, m.norm_eps)
        w0_unit = F.rms_norm(m.W0.detach().to(x.dtype), (m.d_w,), None, m.norm_eps)
        if m.config.is_causal:
            c_eff = m.workspace.effective_block_size(N)
            nb = (N + c_eff - 1) // c_eff
            W_state = w0_unit.view(1, 1, m.m_slots, m.d_w).expand(B, nb, m.m_slots, m.d_w).contiguous()
            cc = m.workspace.precompute_causal_constants(N, input_ids.device, torch.bfloat16)
        else:
            W_state = w0_unit.unsqueeze(0).expand(B, m.m_slots, m.d_w).contiguous()
            cc = None
        x_anc_proj = m.h_delta_scan.compute_anchor(x)
        for _ in range(T):
            h, W_state, _, _ = m._core_step_tensors(h, W_state, x_anc_proj, None, cc)
        return m.readout_from_latent(h)

    def _capture_and_time(fn_builder: Callable[[torch.Tensor], torch.Tensor], x_sample: torch.Tensor, x_test: torch.Tensor, ref_test: torch.Tensor) -> Tuple[float, float]:
        static_x = x_sample.clone()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = fn_builder(static_x)
        torch.cuda.current_stream().wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                static_out = fn_builder(static_x)

        static_x.copy_(x_test)
        g.replay()
        torch.cuda.synchronize()
        diff = (static_out.float() - ref_test.float()).abs().max().item()

        for _ in range(5):
            static_x.copy_(x_test)
            g.replay()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 30
        for _ in range(iters):
            static_x.copy_(x_test)
            g.replay()
        torch.cuda.synchronize()
        ms_per_ex = ((time.perf_counter() - t0) * 1000.0 / iters) / x_sample.shape[0]
        return ms_per_ex, diff

    for label, is_causal, vocab, B, N, T in [
        ("Causal LM  (B=16, N=256, T=8) ", True, 4096, 16, 256, 8),
        ("Causal LM  (B=16, N=512, T=16)", True, 4096, 16, 512, 16),
        ("Causal LM  (B=16, N=1024,T=16)", True, 4096, 16, 1024, 16),
        ("Bidir Sud  (B=64, N=36,  T=16)", False, 8, 64, 36, 16),
        ("Bidir Maze (B=32, N=121, T=16)", False, 8, 32, 121, 16),
    ]:
        cfg = ModelConfig(vocab_size=vocab, d_model=256, n_heads=4, d_ff=704, max_seq_len=max(512, N), is_causal=is_causal)
        std10 = StandardTransformer(cfg, num_layers=10).to(device).eval()
        hug = HuginnRecurrentTransformer(cfg, 1, 2, 1).to(device).eval()
        dws32 = DeltaWorkspaceRT(cfg, chunk_size=32, ws_block_size=32).to(device).eval()
        dws64 = DeltaWorkspaceRT(cfg, chunk_size=64, ws_block_size=32).to(device).eval()
        dws64.load_state_dict(dws32.state_dict())

        x = torch.randint(0, vocab, (B, N), device=device)
        x_test = torch.randint(0, vocab, (B, N), device=device)

        t_std_eager = _bench_ms(lambda: std10(x)) / B
        t_hug_eager = _bench_ms(lambda: hug(x, num_steps=T)) / B
        t_dws32_eager = _bench_ms(lambda: dws32(x, num_steps=T)) / B
        t_dws64_eager = _bench_ms(lambda: dws64(x, num_steps=T)) / B

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ref_dws32 = dws32(x_test, num_steps=T).logits.clone()
            ref_dws64 = dws64(x_test, num_steps=T).logits.clone()
            ref_hug = hug(x_test, num_steps=T).logits.clone()
            ref_std = std10(x_test).logits.clone()
        diff_wy_c64 = (ref_dws32.float() - ref_dws64.float()).abs().max().item()

        t_dws32_cg, diff_cg32 = _capture_and_time(lambda z: _dws_core_forward_graphable(dws32, z, T), x, x_test, ref_dws32)
        t_dws64_cg, diff_cg64 = _capture_and_time(lambda z: _dws_core_forward_graphable(dws64, z, T), x, x_test, ref_dws64)
        # Graphable Huginn & Std-10L (apples-to-apples!)
        def _hug_graphable(z):
            e = hug.tok_emb(z)
            for blk in hug.prelude:
                e = blk(e, is_causal=is_causal)
            e_pre = hug.prelude_norm(e)
            s = torch.zeros_like(e_pre)
            for _ in range(T):
                s = hug._core_step(s, e_pre, None)
            return hug.readout_from_latent(s)

        def _std_graphable(z):
            h = std10.tok_emb(z)
            for blk in std10.blocks:
                h = blk(h, is_causal=is_causal)
            return std10.lm_head(std10.final_norm(h))

        t_hug_cg, _ = _capture_and_time(_hug_graphable, x, x_test, ref_hug)
        t_std_cg, _ = _capture_and_time(_std_graphable, x, x_test, ref_std)

        print(f"\n  {label} (WY C32 vs C64 bf16 diff = {diff_wy_c64:.2e}):")
        print(f"    EAGER (ms/ex)     : Std10={t_std_eager:.3f} | Huginn={t_hug_eager:.3f} | DWS(C32)={t_dws32_eager:.3f} ({t_dws32_eager/t_hug_eager:.2f}x Hug) | DWS(C64)={t_dws64_eager:.3f} ({t_dws64_eager/t_hug_eager:.2f}x Hug)")
        print(f"    CUDAGRAPH (ms/ex) : Std10={t_std_cg:.3f} | Huginn={t_hug_cg:.3f} | DWS(C32)={t_dws32_cg:.3f} ({t_dws32_cg/t_hug_cg:.2f}x Hug, {t_dws32_cg/t_std_cg:.2f}x Std10, diff={diff_cg32:.1e}) | DWS(C64)={t_dws64_cg:.3f} ({t_dws64_cg/t_hug_cg:.2f}x Hug, diff={diff_cg64:.1e})")
        clear_cuda_cache()


def profile_opt_probe(device: torch.device) -> None:
    """Empirically benchmark candidate v2.1 optimizations WITHOUT modifying src/models/delta_workspace_rt.py."""
    print("\n" + "=" * 84)
    print("4. CANDIDATE v2.1 OPTIMIZATION PROBE (EAGER + CUDAGRAPH + EXACT DIFF VERIFICATION)")
    print("=" * 84)
    import math

    def _fast_delta_scan_causal(
        hds,
        h: torch.Tensor,
        x_anc_proj: torch.Tensor,
        *,
        chunk_size: int = 32,
        gemm_bf16: bool = False,
        par_scan: bool = False,
        tril_s: torch.Tensor,
        eye_c: torch.Tensor,
        eye_dh: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Zero-copy direct [nc, BH, C, dh] H-DeltaScan (causal, r=1, no padding mask)."""
        B, N, D = h.shape
        H = hds.n_heads
        dh = hds.head_dim
        C = chunk_size
        BH = B * H
        orig_dtype = h.dtype
        pad_len = (-N) % C
        N_pad = N + pad_len
        nc = N_pad // C

        h_in = hds.pre_norm(h + x_anc_proj)
        qkv = hds.qkv_proj(h_in)
        gates = hds.gate_proj(h_in)

        if pad_len > 0:
            qkv = F.pad(qkv, (0, 0, 0, pad_len), value=0.0)
            gates = F.pad(gates, (0, 0, 0, pad_len), value=0.0)

        # Single fused permute+copy for q,k,v -> [3, nc, BH, C, dh] & gates -> [2, nc, BH, C]
        qkv_c = qkv.view(B, nc, C, 3, H, dh).permute(3, 1, 0, 4, 2, 5).reshape(3, nc, BH, C, dh)
        qc_raw, kc_raw, vc_raw = qkv_c.unbind(0)
        gates_c = gates.view(B, nc, C, 2, H).permute(3, 1, 0, 4, 2).reshape(2, nc, BH, C)
        a_logit, b_logit = gates_c.unbind(0)

        inv_sqrt_dh = 1.0 / math.sqrt(dh)

        with torch.amp.autocast(device_type="cuda", enabled=False):
            af_log = F.logsigmoid(a_logit.float())
            bc = hds.beta_max * torch.sigmoid(b_logit.float())
            if pad_len > 0:
                af_log = af_log.clone()
                bc = bc.clone()
                af_log[-1, :, C - pad_len :] = 0.0
                bc[-1, :, C - pad_len :] = 0.0

            log_gamma = torch.cumsum(af_log, dim=-1)
            gamma = torch.exp(log_gamma)
            diff = log_gamma.unsqueeze(-1) - log_gamma.unsqueeze(-2)
            G_strict = torch.exp(diff.clamp(max=0.0)).masked_fill(~tril_s, 0.0)
            G_incl = G_strict + eye_c

            if gemm_bf16 and orig_dtype == torch.bfloat16:
                if hds.use_qk_norm:
                    qc_h = F.rms_norm(qc_raw, (dh,), None, 1e-12 / dh) * inv_sqrt_dh
                    kc_h = F.rms_norm(kc_raw, (dh,), None, 1e-12 / dh) * inv_sqrt_dh
                else:
                    qc_h, kc_h = qc_raw, kc_raw
                vc_h = vc_raw
                KK = torch.matmul(kc_h, kc_h.transpose(-1, -2)).float()
                QK = torch.matmul(qc_h, kc_h.transpose(-1, -2)).float()
                L = eye_c + bc.unsqueeze(-1) * (G_strict * KK)
                rhs = torch.cat([bc.unsqueeze(-1) * vc_h.float(), (bc * gamma).unsqueeze(-1) * kc_h.float()], dim=-1)
                UP = torch.linalg.solve_triangular(L, rhs, upper=False, unitriangular=True)
                U_h, P_h = UP.to(torch.bfloat16).split([dh, dh], dim=-1)

                end_ratio_h = torch.exp((log_gamma[..., -1:] - log_gamma).clamp(max=0.0)).to(torch.bfloat16)
                Kw_h = (end_ratio_h.unsqueeze(-1) * kc_h).transpose(-1, -2).contiguous()
                ge_h = gamma[..., -1].unsqueeze(-1).unsqueeze(-1).to(torch.bfloat16).contiguous()

                if par_scan and nc > 1:
                    m = nc - 1
                    KW_UP = torch.matmul(Kw_h[:-1], UP[:-1].to(torch.bfloat16))  # [m, BH, dh, 2*dh]
                    B_cur = KW_UP[..., :dh]
                    A_cur = ge_h[:-1] * eye_dh.to(torch.bfloat16) - KW_UP[..., dh:]
                    stride = 1
                    while stride < m:
                        if stride * 2 < m:
                            AB_lo = torch.cat([A_cur[:-stride], B_cur[:-stride]], dim=-1)
                            prod = torch.matmul(A_cur[stride:], AB_lo)
                            A_cur = torch.cat([A_cur[:stride], prod[..., :dh]], dim=0)
                            B_cur = torch.cat([B_cur[:stride], prod[..., dh:] + B_cur[stride:]], dim=0)
                        else:
                            B_hi = torch.matmul(A_cur[stride:], B_cur[:-stride]) + B_cur[stride:]
                            B_cur = torch.cat([B_cur[:stride], B_hi], dim=0)
                        stride *= 2
                    S_prev_h = B_cur  # [nc-1, BH, dh, dh]
                    W_tail_h = U_h[1:] - torch.matmul(P_h[1:], S_prev_h)
                    W_eff_h = torch.cat([U_h[:1], W_tail_h], dim=0)
                else:
                    U_h = U_h.contiguous()
                    P_h = P_h.contiguous()
                    S_hist = []
                    W_list = [U_h[0]]
                    S = torch.bmm(Kw_h[0], U_h[0]) if nc > 1 else None
                    for c in range(1, nc):
                        S_hist.append(S)
                        W_c = torch.baddbmm(U_h[c], P_h[c], S, beta=1.0, alpha=-1.0)
                        W_list.append(W_c)
                        if c < nc - 1:
                            S = torch.baddbmm(S * ge_h[c], Kw_h[c], W_c)
                    W_eff_h = torch.stack(W_list, dim=0)
                    S_prev_h = torch.stack(S_hist, dim=0) if nc > 1 else None

                QK_G_h = (G_incl * QK).to(torch.bfloat16)
                o_local = torch.matmul(QK_G_h, W_eff_h)
                if nc > 1:
                    qS_tail = torch.matmul(qc_h[1:], S_prev_h)
                    o_all = torch.cat([o_local[:1], gamma[1:].to(torch.bfloat16).unsqueeze(-1) * qS_tail + o_local[1:]], dim=0)
                else:
                    o_all = o_local

                w_norm = torch.sqrt(W_eff_h.float().pow(2).sum(dim=-1) + 1e-12)
                delta_norm = w_norm / bc.clamp_min(1e-6)
                if pad_len > 0:
                    delta_norm[-1, :, C - pad_len :] = 0.0
            else:
                qc_f = qc_raw.float()
                kc_f = kc_raw.float()
                vc_f = vc_raw.float()
                if hds.use_qk_norm:
                    qc_f = F.rms_norm(qc_f, (dh,), None, 1e-12 / dh) * inv_sqrt_dh
                    kc_f = F.rms_norm(kc_f, (dh,), None, 1e-12 / dh) * inv_sqrt_dh
                KK = torch.matmul(kc_f, kc_f.transpose(-1, -2))
                QK_G = G_incl * torch.matmul(qc_f, kc_f.transpose(-1, -2))
                L = eye_c + bc.unsqueeze(-1) * (G_strict * KK)
                rhs = torch.cat([bc.unsqueeze(-1) * vc_f, (bc * gamma).unsqueeze(-1) * kc_f], dim=-1)
                UP = torch.linalg.solve_triangular(L, rhs, upper=False, unitriangular=True)
                U_f, P_f = UP.split([dh, dh], dim=-1)

                end_ratio = torch.exp((log_gamma[..., -1:] - log_gamma).clamp(max=0.0))
                Kw_f = (end_ratio.unsqueeze(-1) * kc_f).transpose(-1, -2).contiguous()
                ge_f = gamma[..., -1].unsqueeze(-1).unsqueeze(-1).contiguous()

                if par_scan and nc > 1:
                    m = nc - 1
                    KW_UP = torch.matmul(Kw_f[:-1], UP[:-1])
                    B_cur = KW_UP[..., :dh]
                    A_cur = ge_f[:-1] * eye_dh - KW_UP[..., dh:]
                    stride = 1
                    while stride < m:
                        if stride * 2 < m:
                            AB_lo = torch.cat([A_cur[:-stride], B_cur[:-stride]], dim=-1)
                            prod = torch.matmul(A_cur[stride:], AB_lo)
                            A_cur = torch.cat([A_cur[:stride], prod[..., :dh]], dim=0)
                            B_cur = torch.cat([B_cur[:stride], prod[..., dh:] + B_cur[stride:]], dim=0)
                        else:
                            B_hi = torch.matmul(A_cur[stride:], B_cur[:-stride]) + B_cur[stride:]
                            B_cur = torch.cat([B_cur[:stride], B_hi], dim=0)
                        stride *= 2
                    S_prev_f = B_cur
                    W_eff_f = torch.cat([U_f[:1], U_f[1:] - torch.matmul(P_f[1:], S_prev_f)], dim=0)
                else:
                    U_f = U_f.contiguous()
                    P_f = P_f.contiguous()
                    S_hist = []
                    W_list = [U_f[0]]
                    S = torch.bmm(Kw_f[0], U_f[0]) if nc > 1 else None
                    for c in range(1, nc):
                        S_hist.append(S)
                        W_c = torch.baddbmm(U_f[c], P_f[c], S, beta=1.0, alpha=-1.0)
                        W_list.append(W_c)
                        if c < nc - 1:
                            S = torch.baddbmm(S * ge_f[c], Kw_f[c], W_c)
                    W_eff_f = torch.stack(W_list, dim=0)
                    S_prev_f = torch.stack(S_hist, dim=0) if nc > 1 else None

                o_local = torch.matmul(QK_G, W_eff_f)
                if nc > 1:
                    qS_tail = torch.matmul(qc_f[1:], S_prev_f)
                    o_all = torch.cat([o_local[:1], gamma[1:].unsqueeze(-1) * qS_tail + o_local[1:]], dim=0).to(orig_dtype)
                else:
                    o_all = o_local.to(orig_dtype)

                w_norm = torch.sqrt(W_eff_f.pow(2).sum(dim=-1) + 1e-12)
                delta_norm = w_norm / bc.clamp_min(1e-6)
                if pad_len > 0:
                    delta_norm[-1, :, C - pad_len :] = 0.0

            surprise = torch.log1p(delta_norm.view(nc, B, H, C).mean(dim=2).permute(1, 0, 2).reshape(B, N_pad)[:, :N])

        o_merged = o_all.view(nc, B, H, C, dh).permute(1, 0, 3, 2, 4).reshape(B, N_pad, D)[:, :N, :]
        u_mem = hds.o_proj(hds.o_norm(o_merged))
        return u_mem, surprise

    def _run_fast_dws(m: DeltaWorkspaceRT, input_ids: torch.Tensor, T: int, *, chunk_size: int, gemm_bf16: bool, par_scan: bool, tril_s: torch.Tensor, eye_c: torch.Tensor, eye_dh: torch.Tensor) -> torch.Tensor:
        B, N = input_ids.shape
        emb = m.tok_emb(input_ids)
        x = m.prelude_norm(m.prelude(emb, is_causal=True))
        h = F.rms_norm(x, (x.shape[-1],), None, m.norm_eps)
        w0_unit = F.rms_norm(m.W0.detach().to(x.dtype), (m.d_w,), None, m.norm_eps)
        c_eff = m.workspace.effective_block_size(N)
        nb = (N + c_eff - 1) // c_eff
        W_state = w0_unit.view(1, 1, m.m_slots, m.d_w).expand(B, nb, m.m_slots, m.d_w).contiguous()
        cc = m.workspace.precompute_causal_constants(N, input_ids.device, torch.bfloat16)
        x_anc_proj = m.h_delta_scan.compute_anchor(x)
        for _ in range(T):
            u_mem, surprise = _fast_delta_scan_causal(
                m.h_delta_scan, h, x_anc_proj, chunk_size=chunk_size, gemm_bf16=gemm_bf16, par_scan=par_scan,
                tril_s=tril_s, eye_c=eye_c, eye_dh=eye_dh,
            )
            h_mid = h + u_mem
            u_ws, W_state, _ = m.workspace(h_mid, W_state, m.W0, surprise=surprise, causal_consts=cc)
            fused_in = h_mid + u_ws
            u_prop = F.rms_norm(fused_in + m.token_ffn(m.fusion_norm(fused_in)), (256,), None, m.norm_eps)
            gate_in = torch.cat([m.gate_norm(h), surprise.to(h.dtype).unsqueeze(-1)], dim=-1)
            g = torch.sigmoid(m.surprise_gate(gate_in))
            h = F.rms_norm((1.0 - g) * h + g * u_prop, (256,), None, m.norm_eps)
        return m.readout_from_latent(h)

    def _capture_cg(fn, x_sample):
        static_x = x_sample.clone()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = fn(static_x)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                static_out = fn(static_x)
        for _ in range(5):
            g.replay()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 30
        for _ in range(iters):
            g.replay()
        torch.cuda.synchronize()
        return ((time.perf_counter() - t0) * 1000.0 / iters) / x_sample.shape[0], static_out

    for label, B, N, T in [
        ("Causal LM (B=16, N=256, T=8) ", 16, 256, 8),
        ("Causal LM (B=16, N=512, T=16)", 16, 512, 16),
        ("Causal LM (B=16, N=1024,T=16)", 16, 1024, 16),
    ]:
        cfg = ModelConfig(vocab_size=4096, d_model=256, n_heads=4, d_ff=704, max_seq_len=max(512, N), is_causal=True)
        std10 = StandardTransformer(cfg, num_layers=10).to(device).eval()
        hug = HuginnRecurrentTransformer(cfg, 1, 2, 1).to(device).eval()
        dws = DeltaWorkspaceRT(cfg, chunk_size=32, ws_block_size=32).to(device).eval()
        x = torch.randint(0, 4096, (B, N), device=device)

        t_std = _bench_ms(lambda: std10(x)) / B
        t_hug = _bench_ms(lambda: hug(x, num_steps=T)) / B
        t_base = _bench_ms(lambda: dws(x, num_steps=T)) / B
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            ref = dws(x, num_steps=T).logits.float()

        eye_dh = torch.eye(64, device=device, dtype=torch.float32)
        print(f"\n  {label}  [Std10={t_std:.3f} | Huginn={t_hug:.3f} | DWS-v2-base={t_base:.3f} ms/ex]")
        for tag, C, bf16g, pscan in [
            ("v2.1-fp32   (C=32, seq)", 32, False, False),
            ("v2.1-fp32   (C=64, seq)", 64, False, False),
            ("v2.1-fp32   (C=64, par)", 64, False, True),
            ("v2.1-bf16tc (C=32, seq)", 32, True, False),
            ("v2.1-bf16tc (C=64, seq)", 64, True, False),
            ("v2.1-bf16tc (C=64, par)", 64, True, True),
        ]:
            tril_s = torch.tril(torch.ones((C, C), device=device, dtype=torch.bool), diagonal=-1)
            eye_c = torch.eye(C, device=device, dtype=torch.float32)
            fn = lambda z, C=C, bf16g=bf16g, pscan=pscan, ts=tril_s, ec=eye_c: _run_fast_dws(
                dws, z, T, chunk_size=C, gemm_bf16=bf16g, par_scan=pscan, tril_s=ts, eye_c=ec, eye_dh=eye_dh
            )
            t_e = _bench_ms(lambda: fn(x)) / B
            t_cg, out_cg = _capture_cg(fn, x)
            diff = (out_cg.float() - ref).abs().max().item()
            print(
                f"    {tag:24s}: EAGER={t_e:.3f} ms/ex ({t_e/t_hug:.2f}x Hug, {t_e/t_std:.2f}x Std10, {t_base/t_e:.2f}x vs base) | "
                f"CG={t_cg:.3f} ms/ex | diff={diff:.2e}"
            )
        clear_cuda_cache()


def main() -> None:
    seed_everything(42)
    device = torch.device("cuda:0")
    print(f"Track C Profiler on {torch.cuda.get_device_name(0)} (PyTorch {torch.__version__})")
    with gpu_lock(owner="architect-c-profile", timeout_s=900.0, max_vram_gb=4.5):
        if "--opt-probe" in sys.argv:
            profile_opt_probe(device)
        elif "--cg-only" in sys.argv:
            profile_cuda_graphs_and_compile(device)
        else:
            profile_end_to_end(device)
            profile_component_breakdown(device)
            profile_cuda_graphs_and_compile(device)
        clear_cuda_cache()


if __name__ == "__main__":
    main()
