using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using Unity.InferenceEngine;
using Unity.MLAgents;
using Unity.MLAgents.Policies;
using UnityEngine;

namespace GC14
{
    /// <summary>
    /// Switches between the ways this scene is used:
    ///  - Normal (editor / training): demo keys H, 1, 2, T, R, click, V, -/+ ("-gc14demo A|B|H" picks the start mode).
    ///  - "-gc14selftest -gc14out file": automated Heuristic Only test (seek / fall / idle) -> PASS/FAIL report.
    ///  - "-gc14eval A|B -gc14episodes N -gc14out file.csv [-gc14moveevery K]": Inference Only evaluation of a trained model
    ///    (optionally the target jumps to a new random spot every K physics steps).
    /// </summary>
    [DefaultExecutionOrder(-50)]
    public class RunController : MonoBehaviour
    {
        public const string BehaviorName = "MoveToTarget";

        [Header("Trained models (Assets/Models/*.onnx)")]
        public ModelAsset modelA;
        public ModelAsset modelB;
        [Tooltip("Decision Period each model was trained with (config/MoveToTarget_A.yaml / _B.yaml).")]
        public int decisionPeriodA = 5;
        public int decisionPeriodB = 10;

        [Header("Demo")]
        public AgentHUD hud;

        [Header("Evaluation")]
        public int evalSeed = 2026;
        public float batchTimeScale = 20f;

        enum Mode { Normal, SelfTest, Eval }
        Mode m_Mode = Mode.Normal;
        readonly List<MoveToTargetAgent> m_Agents = new List<MoveToTargetAgent>();
        string m_OutPath;

        // Evaluation
        string m_EvalModelName;
        int m_EvalTarget;
        int m_MoveEvery; // >0: moving-target evaluation, target jumps every N physics steps
        readonly List<EpisodeResult> m_EvalResults = new List<EpisodeResult>();
        System.Random m_ScenarioRng;

        // Self-test
        static readonly ScriptedPolicy[] k_TestPlan =
        {
            ScriptedPolicy.Seek, ScriptedPolicy.Seek, ScriptedPolicy.Seek,
            ScriptedPolicy.RunOffEdge, ScriptedPolicy.RunOffEdge, ScriptedPolicy.RunOffEdge,
            ScriptedPolicy.Idle, ScriptedPolicy.Idle,
        };
        int m_TestIndex;
        readonly List<(ScriptedPolicy policy, EpisodeResult result, Vector3 agentStart, Vector3 targetStart)> m_TestLog =
            new List<(ScriptedPolicy, EpisodeResult, Vector3, Vector3)>();
        Vector3 m_TestAgentStart, m_TestTargetStart;

        public string ModeLabel => m_Mode switch
        {
            Mode.SelfTest => "Self-test (Heuristic Only, scripted)",
            Mode.Eval => $"Evaluation (Inference Only, model {m_EvalModelName})",
            _ => null,
        };

        void Awake()
        {
            if (CommandLine.Has("-gc14selftest")) m_Mode = Mode.SelfTest;
            else if (CommandLine.Get("-gc14eval") != null) m_Mode = Mode.Eval;
            if (m_Mode == Mode.Normal) return;

            m_OutPath = CommandLine.Get("-gc14out", Path.Combine(Application.persistentDataPath, "gc14_out.txt"));
            Time.timeScale = batchTimeScale;
            Application.targetFrameRate = -1;
            QualitySettings.vSyncCount = 0;

            if (m_Mode == Mode.Eval)
            {
                m_EvalModelName = CommandLine.Get("-gc14eval").ToUpperInvariant();
                m_EvalTarget = CommandLine.GetInt("-gc14episodes", 500);
                m_MoveEvery = CommandLine.GetInt("-gc14moveevery", 0);
                UnityEngine.Random.InitState(evalSeed); // RelocateTarget uses UnityEngine.Random
                m_ScenarioRng = new System.Random(evalSeed);
                MoveToTargetAgent.ScenarioSource = NextScenario;
            }
        }

        void OnDestroy() => MoveToTargetAgent.ScenarioSource = null;

        void FixedUpdate()
        {
            if (m_Mode != Mode.Eval || m_MoveEvery <= 0) return;
            foreach (var a in m_Agents)
                if (a.StepCount > 0 && a.StepCount % m_MoveEvery == 0) a.RelocateTarget();
        }

        (Vector3, Vector3) NextScenario()
        {
            // Same seeded sequence for every model -> fair comparison.
            float R(float a) => (float)(m_ScenarioRng.NextDouble() * 2.0 - 1.0) * a;
            const float range = 4f, minDist = 2.5f;
            Vector3 a = new Vector3(R(range), 0f, R(range)), t;
            do { t = new Vector3(R(range), 0f, R(range)); }
            while (Vector3.Distance(a, t) < minDist);
            return (a, t);
        }

        void Start()
        {
            m_Agents.AddRange(FindObjectsByType<MoveToTargetAgent>(FindObjectsSortMode.InstanceID));

            if (m_Mode == Mode.Eval)
            {
                ModelAsset model = m_EvalModelName == "B" ? modelB : modelA;
                if (model == null)
                {
                    Debug.LogError($"[GC14] Model {m_EvalModelName} is not assigned on RunController.");
                    Quit(2);
                    return;
                }
                foreach (var a in m_Agents)
                {
                    // Model first: switching to InferenceOnly without a model throws.
                    a.SetModel(BehaviorName, model, InferenceDevice.Burst);
                    a.SetDecisionPeriod(PeriodFor(model));
                    a.GetComponent<BehaviorParameters>().BehaviorType = BehaviorType.InferenceOnly;
                    a.EpisodeFinished += OnEvalEpisode;
                    a.RestartEpisode(); // start from the seeded scenarios
                }
                Debug.Log($"[GC14] Evaluating model {m_EvalModelName} ({model.name}) on {m_EvalTarget} episodes with {m_Agents.Count} areas, moving target every {m_MoveEvery} steps (0 = static).");
            }
            else if (m_Mode == Mode.Normal)
            {
                // Model chosen in the Inspector (menu GC14 > Mode): run it with the period it was trained with.
                if (!Academy.Instance.IsCommunicatorOn)
                    foreach (var a in m_Agents)
                    {
                        var bp = a.GetComponent<BehaviorParameters>();
                        if (bp.BehaviorType != BehaviorType.HeuristicOnly && bp.Model != null) a.SetDecisionPeriod(PeriodFor(bp.Model));
                    }

                // "-gc14demo A|B|H": start the player directly in a demo mode (Inference A/B or Heuristic).
                string demo = CommandLine.Get("-gc14demo");
                if (demo != null && !Academy.Instance.IsCommunicatorOn)
                {
                    demo = demo.ToUpperInvariant();
                    if (demo == "A" && modelA != null) SetAll(BehaviorType.InferenceOnly, modelA, "INFERENCE  -  Model A (Baseline, Decision Period 5)");
                    else if (demo == "B" && modelB != null) SetAll(BehaviorType.InferenceOnly, modelB, "INFERENCE  -  Model B (Decision Period 10)");
                    else if (demo == "H") SetAll(BehaviorType.HeuristicOnly, null, "HEURISTIC ONLY  -  kendalikan dengan WASD");
                }
            }
            else if (m_Mode == Mode.SelfTest)
            {
                var agent = m_Agents[0];
                for (int i = 1; i < m_Agents.Count; i++) m_Agents[i].gameObject.SetActive(false);
                agent.GetComponent<BehaviorParameters>().BehaviorType = BehaviorType.HeuristicOnly;
                agent.scriptedPolicy = k_TestPlan[0];
                agent.EpisodeFinished += OnTestEpisode;
                agent.EpisodeStarted += RememberTestStart;
                agent.RestartEpisode();
            }
        }

        static readonly float[] k_Speeds = { 0.25f, 0.5f, 1f, 2f, 4f };
        int m_SpeedIndex = 2;

        void Update()
        {
            if (m_Mode != Mode.Normal) return;
            if (Input.GetKeyDown(KeyCode.V)) AgentVisual.ShowObservation = !AgentVisual.ShowObservation;
            if (Academy.Instance.IsCommunicatorOn) return; // the trainer is in control

            if (Input.GetKeyDown(KeyCode.H)) SetAll(BehaviorType.HeuristicOnly, null, "HEURISTIC ONLY  -  kendalikan dengan WASD");
            if (Input.GetKeyDown(KeyCode.Alpha1) && modelA != null) SetAll(BehaviorType.InferenceOnly, modelA, "INFERENCE  -  Model A (Baseline, Decision Period 5)");
            if (Input.GetKeyDown(KeyCode.Alpha2) && modelB != null) SetAll(BehaviorType.InferenceOnly, modelB, "INFERENCE  -  Model B (Decision Period 10)");
            if (Input.GetKeyDown(KeyCode.T)) foreach (var a in m_Agents) a.RelocateTarget();
            if (Input.GetKeyDown(KeyCode.R)) foreach (var a in m_Agents) a.RestartEpisode();
            if (Input.GetMouseButtonDown(0)) PlaceTargetAtMouse();

            int speed = m_SpeedIndex;
            if (Input.GetKeyDown(KeyCode.Minus) || Input.GetKeyDown(KeyCode.KeypadMinus)) speed--;
            if (Input.GetKeyDown(KeyCode.Equals) || Input.GetKeyDown(KeyCode.Plus) || Input.GetKeyDown(KeyCode.KeypadPlus)) speed++;
            speed = Mathf.Clamp(speed, 0, k_Speeds.Length - 1);
            if (speed != m_SpeedIndex)
            {
                m_SpeedIndex = speed;
                Time.timeScale = k_Speeds[speed];
                if (hud != null) hud.Toast($"Kecepatan simulasi x{Time.timeScale:0.##}");
            }
        }

        void PlaceTargetAtMouse()
        {
            var cam = Camera.main;
            if (cam == null) return;
            if (!Physics.Raycast(cam.ScreenPointToRay(Input.mousePosition), out var hit, 500f, ~0, QueryTriggerInteraction.Ignore)) return;
            if (hit.collider.name != "Ground" || hit.collider.transform.parent == null) return;
            var area = hit.collider.transform.parent;
            var agent = area.GetComponentInChildren<MoveToTargetAgent>();
            if (agent != null) agent.RelocateTargetTo(area.InverseTransformPoint(hit.point));
        }

        /// <summary>Model B was trained with Decision Period 10; A and the heuristic use 5.</summary>
        int PeriodFor(ModelAsset model) => model != null && model == modelB ? decisionPeriodB : decisionPeriodA;

        void SetAll(BehaviorType type, ModelAsset model, string message)
        {
            foreach (var a in m_Agents)
            {
                a.scriptedPolicy = ScriptedPolicy.Keyboard;
                if (model != null) a.SetModel(BehaviorName, model); // model before InferenceOnly
                a.SetDecisionPeriod(PeriodFor(model));
                a.GetComponent<BehaviorParameters>().BehaviorType = type;
                a.RestartEpisode();
            }
            if (hud != null)
            {
                hud.ResetStats();
                hud.Toast(message);
            }
        }

        // ---------------- Evaluation ----------------

        void OnEvalEpisode(MoveToTargetAgent agent, EpisodeResult r)
        {
            if (m_EvalResults.Count >= m_EvalTarget) return;
            m_EvalResults.Add(r);
            if (m_EvalResults.Count == m_EvalTarget) WriteEval();
        }

        void WriteEval()
        {
            var ci = CultureInfo.InvariantCulture;
            var sb = new StringBuilder("model,episode,outcome,steps,reward,start_distance,displacement,path_length,path_efficiency,action_change_per_decision,start_speed\n");
            for (int i = 0; i < m_EvalResults.Count; i++)
            {
                var r = m_EvalResults[i];
                float eff = r.Outcome == EpisodeOutcome.Success && r.PathLength > 1e-3f ? Mathf.Clamp01(r.Displacement / r.PathLength) : 0f;
                sb.AppendLine(string.Join(",", m_EvalModelName, (i + 1).ToString(ci), r.Outcome.ToString(),
                    r.Steps.ToString(ci), r.Reward.ToString("F4", ci), r.StartDistance.ToString("F3", ci),
                    r.Displacement.ToString("F3", ci), r.PathLength.ToString("F3", ci), eff.ToString("F3", ci), r.ActionChangePerDecision.ToString("F4", ci),
                    r.StartSpeed.ToString("F4", ci)));
            }
            WriteFile(sb.ToString());
            Debug.Log($"[GC14] Evaluation finished: {m_EvalResults.Count} episodes -> {m_OutPath}");
            Quit(0);
        }

        // ---------------- Self-test ----------------

        void RememberTestStart(MoveToTargetAgent agent)
        {
            m_TestAgentStart = agent.transform.localPosition;
            m_TestTargetStart = agent.target.localPosition;
        }

        void OnTestEpisode(MoveToTargetAgent agent, EpisodeResult r)
        {
            m_TestLog.Add((k_TestPlan[m_TestIndex], r, m_TestAgentStart, m_TestTargetStart));
            m_TestIndex++;
            if (m_TestIndex >= k_TestPlan.Length)
            {
                agent.EpisodeFinished -= OnTestEpisode;
                agent.EpisodeStarted -= RememberTestStart;
                WriteTestReport(agent);
                return;
            }
            agent.scriptedPolicy = k_TestPlan[m_TestIndex];
        }

        void WriteTestReport(MoveToTargetAgent agent)
        {
            var ci = CultureInfo.InvariantCulture;
            var sb = new StringBuilder();
            bool allPass = true;
            void Check(string name, bool ok, string detail)
            {
                allPass &= ok;
                sb.AppendLine($"[{(ok ? "PASS" : "FAIL")}] {name} - {detail}");
            }

            sb.AppendLine("GC14 Heuristic Only self-test");
            sb.AppendLine($"Behavior: {BehaviorName}, MaxStep {agent.MaxStep}, DecisionPeriod {agent.DecisionPeriod}, StepPenalty {agent.stepPenalty.ToString(ci)}");
            sb.AppendLine();
            sb.AppendLine("ep | policy     | outcome | steps | reward  | start_speed | agent_start      | target_start");
            for (int i = 0; i < m_TestLog.Count; i++)
            {
                var (p, r, a, t) = m_TestLog[i];
                sb.AppendLine(string.Format(ci, "{0,2} | {1,-10} | {2,-7} | {3,5} | {4,7:F3} | {5,11:F4} | ({6,5:F2},{7,5:F2}) | ({8,5:F2},{9,5:F2})",
                    i + 1, p, r.Outcome, r.Steps, r.Reward, r.StartSpeed, a.x, a.z, t.x, t.z));
            }
            sb.AppendLine();

            bool Each(ScriptedPolicy p, System.Func<EpisodeResult, bool> f)
            {
                foreach (var e in m_TestLog) if (e.policy == p && !f(e.result)) return false;
                return true;
            }

            float pen = agent.stepPenalty;
            Check("Reach target -> Success, reward = +1 + steps*penalty", Each(ScriptedPolicy.Seek,
                r => r.Outcome == EpisodeOutcome.Success && Mathf.Abs(r.Reward - (1f + r.Steps * pen)) < 0.01f), "Seek episodes");
            Check("Fall off arena -> Fall, reward = -1 + steps*penalty", Each(ScriptedPolicy.RunOffEdge,
                r => r.Outcome == EpisodeOutcome.Fall && Mathf.Abs(r.Reward - (-1f + r.Steps * pen)) < 0.01f), "RunOffEdge episodes");
            Check($"No goal -> Timeout at MaxStep ({agent.MaxStep})", Each(ScriptedPolicy.Idle,
                r => r.Outcome == EpisodeOutcome.Timeout && r.Steps >= agent.MaxStep - 1 && Mathf.Abs(r.Reward - r.Steps * pen) < 0.01f), "Idle episodes");
            Check("Velocity reset at episode start", Each(ScriptedPolicy.Seek, r => r.StartSpeed < 0.05f)
                && Each(ScriptedPolicy.RunOffEdge, r => r.StartSpeed < 0.05f) && Each(ScriptedPolicy.Idle, r => r.StartSpeed < 0.05f),
                "speed on first step < 0.05 for every episode (also right after a fall)");

            var starts = new HashSet<string>();
            foreach (var e in m_TestLog) starts.Add($"{e.agentStart.x:F2},{e.agentStart.z:F2}|{e.targetStart.x:F2},{e.targetStart.z:F2}");
            Check("Agent and Target positions randomised every episode", starts.Count == m_TestLog.Count,
                $"{starts.Count} distinct spawn pairs in {m_TestLog.Count} episodes");

            sb.AppendLine();
            sb.AppendLine(allPass ? "RESULT: ALL PASS" : "RESULT: SOME CHECKS FAILED");
            WriteFile(sb.ToString());
            Debug.Log("[GC14] Self-test finished:\n" + sb);
            Quit(allPass ? 0 : 1);
        }

        // ---------------- Helpers ----------------

        void WriteFile(string text)
        {
            var dir = Path.GetDirectoryName(m_OutPath);
            if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
            File.WriteAllText(m_OutPath, text);
        }

        static void Quit(int code)
        {
#if UNITY_EDITOR
            UnityEditor.EditorApplication.isPlaying = false;
#else
            Application.Quit(code);
#endif
        }
    }
}
