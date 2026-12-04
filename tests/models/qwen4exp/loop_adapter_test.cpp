// Host-only checks for the qwen4exp recurrent loop adapter's default (unloaded) contract and error handling.
#include "basalt/models/qwen4exp/kernels/loop_adapter.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

}  // namespace

int main() {
    using namespace basalt::kernels;

    const LoopAdapter& la = loop_adapter();
    check(!la.loaded(), "default loop adapter is unloaded");
    check(la.num_passes == 1, "default num_passes is 1");
    check(la.extra_passes() == 0, "default extra_passes is 0");
    check(loop_extra_gdn_slots(0, 48, 4) == 0, "no extra GDN slots when unloaded");
    check(loop_extra_qsa_slots(0, 48, 4) == 0, "no extra QSA slots when unloaded");

    const auto sched = build_loop_schedule(48, 4, 0, 48);
    check(sched.size() == 48, "unloaded schedule has 48 steps");
    int64_t gdn = 0, qsa = 0;
    for (int64_t l = 0; l < 48; ++l) {
        const LoopStep& s = sched[(size_t) l];
        check(s.layer == l && s.pass == 0, "unloaded step matches physical layer at pass 0");
        check(!s.run_workspace_entry && !s.run_cross_pass_mixer, "no loop hooks when unloaded");
        check(!s.save_anchor_before && !s.save_anchor_after && !s.save_mprev_after, "no anchor/mprev copies when unloaded");
        check(s.pending_before == (l > 0), "unloaded pending_before matches stock");
        check(s.materialize_after == (l == 47), "unloaded materialize_after only on final layer");
        check(loop_tap_pass(s, la), "loop_tap_pass is always true when unloaded");
        if ((l % 4) == 3) {
            check(s.qsa_slot == qsa++ && s.gdn_slot == -1, "QSA ordinal matches stock");
        } else {
            check(s.gdn_slot == gdn++ && s.qsa_slot == -1, "GDN ordinal matches stock");
        }
    }
    check(gdn == 36 && qsa == 12, "36 GDN and 12 QSA slots");

    std::string summary, err;
    const bool ok = loop_adapter_load("/nonexistent/loop_adapter.safetensors", 2, 0.0f, 48, 2560, 4, summary, err);
    check(!ok && !err.empty(), "missing checkpoint returns false with error message");
    check(!loop_adapter().loaded(), "failed load leaves adapter unloaded");

    // Host checks for dynamic LoopCD-Hidden schedule & </think> override.
    {
        LoopAdapter d;
        d.is_loaded = true;
        d.num_passes = 2;
        d.cd_omega = 0.0f;
        check(!d.cd_active(), "cd_active false when omega=0 and no decay/answer override");

        d.cd_omega = 0.25f;
        d.cd_decay_start = 6000;
        d.cd_decay_end = 12000;
        d.cd_min_omega = 0.0f;
        d.cd_answer_omega = 0.0f;
        check(d.cd_active(), "cd_active true with dynamic decay schedule");
        check(std::fabs(d.effective_cd_omega(0, false) - 0.25f) < 1e-6f, "omega holds before decay_start");
        check(std::fabs(d.effective_cd_omega(6000, false) - 0.25f) < 1e-6f, "omega holds at decay_start");
        check(std::fabs(d.effective_cd_omega(9000, false) - 0.125f) < 1e-6f, "omega linearly decays at midpoint");
        check(std::fabs(d.effective_cd_omega(12000, false) - 0.0f) < 1e-6f, "omega reaches min at decay_end");
        check(std::fabs(d.effective_cd_omega(20000, false) - 0.0f) < 1e-6f, "omega stays at min after decay_end");
        check(std::fabs(d.effective_cd_omega(100, true) - 0.0f) < 1e-6f, "answer_omega overrides immediately after </think>");

        LoopAdapter inv;
        inv.is_loaded = true;
        inv.num_passes = 2;
        inv.cd_omega = 0.0f;
        inv.cd_answer_omega = 0.2f;
        check(inv.cd_active(), "cd_active true for inverse schedule (cd_omega=0, answer_omega=0.2)");
        check(std::fabs(inv.effective_cd_omega(500, false) - 0.0f) < 1e-6f, "inverse schedule 0 during thinking");
        check(std::fabs(inv.effective_cd_omega(500, true) - 0.2f) < 1e-6f, "inverse schedule 0.2 after </think>");
    }

    // Host checks for 2-GPU looped prompt-split schedule parity (Pass0 + Tail == Full) and contiguous Tail ordinals.
    {
        auto verify_split = [&](int passes, int core_start, int core_end, int64_t n_layers, int64_t qsa_interval) {
            LoopAdapter la;
            la.is_loaded = true;
            la.num_passes = passes;
            la.core_start = core_start;
            la.core_end = core_end;
            la.n_layers = n_layers;

            const auto full = build_loop_schedule_stage_for(la, n_layers, qsa_interval, 0, n_layers, LoopStage::Full);
            const auto p0 = build_loop_schedule_stage_for(la, n_layers, qsa_interval, 0, core_end, LoopStage::Pass0);
            const auto tail = build_loop_schedule_stage_for(la, n_layers, qsa_interval, core_start, n_layers, LoopStage::Tail);

            check(p0.size() == (size_t) core_end, "Pass0 step count equals core_end");
            check(p0.size() + tail.size() == full.size(), "Pass0 + Tail step count matches Full");

            // Check Pass0 + Tail concatenation matches Full on every step (except L=core_end-1 pass 0 save_mprev_after,
            // which Tail handles on entry by seeding R_mprev / R_m0 from the handed-off/in-place R).
            int64_t p0_max_gdn = -1, p0_max_qsa = -1;
            int64_t tail_min_gdn = INT64_MAX, tail_max_gdn = -1;
            int64_t tail_min_qsa = INT64_MAX, tail_max_qsa = -1;
            std::vector<bool> tail_gdn_seen, tail_qsa_seen;
            const int64_t g0_tail = core_end - core_end / qsa_interval;
            const int64_t q0_tail = core_end / qsa_interval;
            int64_t core_gdn = 0, core_qsa = 0;
            for (int64_t l = core_start; l < core_end; ++l) {
                if ((l % qsa_interval) == (qsa_interval - 1)) ++core_qsa;
                else ++core_gdn;
            }
            const int64_t g_end_tail = (n_layers - n_layers / qsa_interval) + core_gdn * (passes - 1);
            const int64_t q_end_tail = (n_layers / qsa_interval) + core_qsa * (passes - 1);
            tail_gdn_seen.assign((size_t) (g_end_tail - g0_tail), false);
            tail_qsa_seen.assign((size_t) (q_end_tail - q0_tail), false);

            for (size_t i = 0; i < full.size(); ++i) {
                const bool in_p0 = i < p0.size();
                const LoopStep& a = full[i];
                const LoopStep& b = in_p0 ? p0[i] : tail[i - p0.size()];
                check(a.layer == b.layer && a.pass == b.pass && a.core_step == b.core_step,
                      "Pass0/Tail layer, pass, core_step match Full");
                check(a.gdn_slot == b.gdn_slot && a.qsa_slot == b.qsa_slot,
                      "Pass0/Tail global GDN/QSA slot ordinals match Full");
                check(a.save_anchor_before == b.save_anchor_before && a.save_anchor_after == b.save_anchor_after,
                      "Pass0/Tail anchor flags match Full");
                check(a.run_workspace_entry == b.run_workspace_entry && a.run_cross_pass_mixer == b.run_cross_pass_mixer,
                      "Pass0/Tail entry/mixer flags match Full");
                check(a.materialize_after == b.materialize_after && a.pending_before == b.pending_before,
                      "Pass0/Tail materialize_after and pending_before match Full");
                if (in_p0 && i + 1 == p0.size()) {
                    check(a.save_mprev_after && !b.save_mprev_after && b.materialize_after,
                          "Pass0 exit materializes R for Tail entry seed");
                } else {
                    check(a.save_mprev_after == b.save_mprev_after, "Pass0/Tail save_mprev_after matches Full");
                }
                if (in_p0) {
                    if (b.gdn_slot >= 0) p0_max_gdn = std::max(p0_max_gdn, b.gdn_slot);
                    if (b.qsa_slot >= 0) p0_max_qsa = std::max(p0_max_qsa, b.qsa_slot);
                } else {
                    if (b.gdn_slot >= 0) {
                        tail_min_gdn = std::min(tail_min_gdn, b.gdn_slot);
                        tail_max_gdn = std::max(tail_max_gdn, b.gdn_slot);
                        check(b.gdn_slot >= g0_tail && b.gdn_slot < g_end_tail, "Tail GDN slot in contiguous range");
                        if (b.gdn_slot >= g0_tail && b.gdn_slot < g_end_tail)
                            tail_gdn_seen[(size_t) (b.gdn_slot - g0_tail)] = true;
                    }
                    if (b.qsa_slot >= 0) {
                        tail_min_qsa = std::min(tail_min_qsa, b.qsa_slot);
                        tail_max_qsa = std::max(tail_max_qsa, b.qsa_slot);
                        check(b.qsa_slot >= q0_tail && b.qsa_slot < q_end_tail, "Tail QSA slot in contiguous range");
                        if (b.qsa_slot >= q0_tail && b.qsa_slot < q_end_tail)
                            tail_qsa_seen[(size_t) (b.qsa_slot - q0_tail)] = true;
                    }
                }
            }
            check(p0_max_gdn < tail_min_gdn && p0_max_qsa < tail_min_qsa, "Pass0 and Tail state slots are strictly disjoint");
            check(tail_min_gdn == g0_tail && tail_max_gdn == g_end_tail - 1, "Tail GDN slot range is exact");
            check(tail_min_qsa == q0_tail && tail_max_qsa == q_end_tail - 1, "Tail QSA slot range is exact");
            for (bool s : tail_gdn_seen) check(s, "every Tail GDN slot in contiguous range is visited");
            for (bool s : tail_qsa_seen) check(s, "every Tail QSA slot in contiguous range is visited");
        };

        verify_split(2, 16, 32, 48, 4);   // Qwen3.8 standard T=2 (32 / 32 split)
        verify_split(3, 16, 32, 48, 4);   // Qwen3.8 T=3 (32 / 48 split)
        verify_split(2, 15, 31, 48, 4);   // non-QSA-aligned core boundaries
    }

    if (g_fail > 0) return 1;
    std::printf("qwen4exp_loop_adapter_test: ok\n");
    return 0;
}
