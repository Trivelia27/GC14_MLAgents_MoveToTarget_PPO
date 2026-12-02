using System.Collections.Generic;
using Unity.MLAgents;
using Unity.MLAgents.Policies;
using UnityEngine;
using UnityEngine.UI;

namespace GC14
{
    /// <summary>
    /// Runtime HUD (uGUI built from code) for the demo video: mode, Observation and Action bars,
    /// reward, episode progress, success statistics, reward sparkline and outcome toasts. Tab = hide/show.
    /// </summary>
    public class AgentHUD : MonoBehaviour
    {
        public MoveToTargetAgent agent;
        public RunController runner;
        public CameraRig cameraRig;

        static readonly Color Panel = new Color(0.055f, 0.07f, 0.1f, 0.88f);
        static readonly Color Line = new Color(1f, 1f, 1f, 0.08f);
        static readonly Color Dim = new Color(0.62f, 0.68f, 0.76f);
        static readonly Color Accent = new Color(0.36f, 0.78f, 1f);
        static readonly Color Good = new Color(0.32f, 0.9f, 0.52f);
        static readonly Color Bad = new Color(0.98f, 0.36f, 0.33f);
        static readonly Color Warn = new Color(1f, 0.78f, 0.3f);
        static readonly Color Neg = new Color(1f, 0.55f, 0.35f);

        Font m_Font, m_Bold;
        GameObject m_Root;
        Text m_Mode, m_ModeSub, m_Toast, m_Footer;
        Image m_ModePill;
        readonly Text[] m_ObsVal = new Text[5];
        readonly Image[] m_ObsBar = new Image[5];
        readonly Text[] m_ActVal = new Text[2];
        readonly Image[] m_ActBar = new Image[2];
        Text m_StepReward, m_CumReward, m_Steps, m_Params, m_Episode, m_Counts, m_Rate, m_Last;
        readonly Image[] m_Spark = new Image[30];
        Image m_StepFill;
        float m_ToastTime;

        int m_Success, m_Fall, m_Timeout;
        readonly List<EpisodeResult> m_History = new List<EpisodeResult>();

        void Awake()
        {
            // Decimal point everywhere (the OS locale may use a comma).
            System.Globalization.CultureInfo.DefaultThreadCurrentCulture = System.Globalization.CultureInfo.InvariantCulture;
            System.Threading.Thread.CurrentThread.CurrentCulture = System.Globalization.CultureInfo.InvariantCulture;
        }

        void Start()
        {
            if (SystemInfo.graphicsDeviceType == UnityEngine.Rendering.GraphicsDeviceType.Null || agent == null)
            {
                enabled = false; // --no-graphics training / evaluation: no UI needed
                return;
            }
            m_Font = Font.CreateDynamicFontFromOSFont(new[] { "Segoe UI", "Arial" }, 16);
            m_Bold = Font.CreateDynamicFontFromOSFont(new[] { "Segoe UI Semibold", "Bahnschrift", "Arial" }, 16);
            Build();
            agent.EpisodeFinished += OnEpisode;
        }

        void OnDestroy()
        {
            if (agent != null) agent.EpisodeFinished -= OnEpisode;
        }

        void OnEpisode(MoveToTargetAgent a, EpisodeResult r)
        {
            if (r.Outcome == EpisodeOutcome.Success) m_Success++;
            else if (r.Outcome == EpisodeOutcome.Fall) m_Fall++;
            else m_Timeout++;
            m_History.Add(r);
            if (m_History.Count > 200) m_History.RemoveAt(0);
            switch (r.Outcome)
            {
                case EpisodeOutcome.Success: Toast($"TARGET TERCAPAI   reward episode {r.Reward:+0.000;-0.000}", Good); break;
                case EpisodeOutcome.Fall: Toast($"JATUH DARI ARENA   reward episode {r.Reward:+0.000;-0.000}", Bad); break;
                default: Toast($"MAX STEP TERCAPAI   reward episode {r.Reward:+0.000;-0.000}", Warn); break;
            }
        }

        /// <summary>Clears the success statistics (called when the controlling policy changes).</summary>
        public void ResetStats()
        {
            m_Success = m_Fall = m_Timeout = 0;
            m_History.Clear();
        }

        public void Toast(string msg, Color c)
        {
            if (m_Toast == null) return;
            m_Toast.text = msg;
            m_Toast.color = c;
            m_ToastTime = 2.2f;
        }

        public void Toast(string msg) => Toast(msg, Accent);

        void Update()
        {
            if (m_Root == null) return;
            if (Input.GetKeyDown(KeyCode.Tab)) m_Root.SetActive(!m_Root.activeSelf);
            if (!m_Root.activeSelf) return;

            // ---- mode ----
            var bp = agent.GetComponent<BehaviorParameters>();
            string modeText, sub;
            Color mc;
            if (runner != null && runner.ModeLabel != null)
            {
                modeText = "EVALUASI OTOMATIS"; sub = runner.ModeLabel; mc = Warn;
            }
            else if (bp.BehaviorType == BehaviorType.HeuristicOnly)
            {
                modeText = "HEURISTIC ONLY"; sub = "Aksi dari keyboard (WASD / panah)"; mc = Accent;
            }
            else if (bp.BehaviorType == BehaviorType.InferenceOnly)
            {
                modeText = "INFERENCE ONLY"; sub = $"Model {(bp.Model != null ? bp.Model.name : "-")}.onnx  -  tanpa Python trainer"; mc = Good;
            }
            else if (Academy.Instance.IsCommunicatorOn)
            {
                modeText = "TRAINING  (PPO)"; sub = "mlagents-learn (Python) terhubung dan mengendalikan agent"; mc = Warn;
            }
            else
            {
                modeText = "DEFAULT"; sub = bp.Model != null ? $"Tanpa trainer -> inference {bp.Model.name}" : "Tanpa trainer & model -> heuristic"; mc = Dim;
            }
            m_Mode.text = modeText;
            m_Mode.color = mc;
            m_ModePill.color = new Color(mc.r, mc.g, mc.b, 0.2f);
            m_ModeSub.text = sub;

            // ---- observation / action ----
            var o = agent.LastObservation;
            for (int i = 0; i < 5; i++)
            {
                m_ObsVal[i].text = o[i].ToString("+0.000;-0.000; 0.000");
                SetBar(m_ObsBar[i], o[i], i == 2);
            }
            var act = agent.LastAction;
            for (int i = 0; i < 2; i++)
            {
                m_ActVal[i].text = act[i].ToString("+0.000;-0.000; 0.000");
                SetBar(m_ActBar[i], act[i], false);
            }

            // ---- reward / episode ----
            float sr = agent.LastStepReward;
            m_StepReward.text = sr.ToString("+0.0000;-0.0000;0.0000");
            m_StepReward.color = sr > 0.01f ? Good : sr < -0.01f ? Bad : Color.white;
            float cum = agent.EpisodeReward;
            m_CumReward.text = cum.ToString("+0.000;-0.000;0.000");
            m_CumReward.color = cum >= 0f ? Good : Bad;
            m_Episode.text = $"Episode ke-{agent.EpisodeCount + 1}";
            m_Steps.text = $"{agent.StepCount} / {agent.MaxStep}";
            m_StepFill.fillAmount = agent.MaxStep > 0 ? Mathf.Clamp01(agent.StepCount / (float)agent.MaxStep) : 0f;
            m_Params.text = $"Decision Period {agent.DecisionPeriod}   |   Step Penalty {agent.stepPenalty:0.####}   |   Max Step {agent.MaxStep}";

            int total = m_Success + m_Fall + m_Timeout;
            m_Counts.text = $"Tercapai {m_Success}     Jatuh {m_Fall}     Max Step {m_Timeout}";
            int last = Mathf.Min(20, m_History.Count), lastOk = 0;
            for (int i = m_History.Count - last; i < m_History.Count; i++)
                if (m_History[i].Outcome == EpisodeOutcome.Success) lastOk++;
            m_Rate.text = total > 0
                ? $"Success rate {100f * m_Success / total:0.0}%    (20 terakhir: {(last > 0 ? 100f * lastOk / last : 0f):0}%)"
                : "Success rate  -";
            if (m_History.Count > 0)
            {
                var r = m_History[m_History.Count - 1];
                float eff = r.PathLength > 1e-3f ? Mathf.Clamp01(r.Displacement / r.PathLength) : 0f;
                m_Last.text = r.Outcome == EpisodeOutcome.Success
                    ? $"Terakhir: TERCAPAI (+1)  |  {r.Steps} step  |  efisiensi lintasan {100f * eff:0}%"
                    : r.Outcome == EpisodeOutcome.Fall ? $"Terakhir: JATUH (-1)  |  {r.Steps} step" : $"Terakhir: MAX STEP  |  {r.Steps} step";
                m_Last.color = r.Outcome == EpisodeOutcome.Success ? Good : r.Outcome == EpisodeOutcome.Fall ? Bad : Warn;
            }
            else m_Last.text = "";

            for (int i = 0; i < m_Spark.Length; i++)
            {
                int idx = m_History.Count - m_Spark.Length + i;
                var img = m_Spark[i];
                var rt = img.rectTransform;
                if (idx < 0)
                {
                    rt.sizeDelta = new Vector2(rt.sizeDelta.x, 2f);
                    rt.anchoredPosition = new Vector2(rt.anchoredPosition.x, 0f);
                    img.color = Line;
                    continue;
                }
                var r = m_History[idx];
                float h = Mathf.Max(2f, Mathf.Clamp(Mathf.Abs(r.Reward), 0.02f, 1.2f) / 1.2f * 34f);
                rt.sizeDelta = new Vector2(rt.sizeDelta.x, h);
                rt.anchoredPosition = new Vector2(rt.anchoredPosition.x, r.Reward >= 0f ? 0f : -h);
                img.color = r.Outcome == EpisodeOutcome.Success ? Good : r.Outcome == EpisodeOutcome.Fall ? Bad : Warn;
            }

            m_Footer.text = $"Kamera: {(cameraRig != null ? cameraRig.ViewName : "-")}    Kecepatan x{Time.timeScale:0.##}    Garis observasi: {(AgentVisual.ShowObservation ? "ON" : "OFF")}";

            if (m_ToastTime > 0f)
            {
                m_ToastTime -= Time.unscaledDeltaTime;
                var c = m_Toast.color;
                c.a = Mathf.Clamp01(m_ToastTime / 0.4f);
                m_Toast.color = c;
                m_Toast.transform.parent.gameObject.SetActive(true);
            }
            else m_Toast.transform.parent.gameObject.SetActive(false);
        }

        static void SetBar(Image bar, float v, bool unipolar)
        {
            var rt = bar.rectTransform;
            float w = ((RectTransform)rt.parent).rect.width;
            if (unipolar)
            {
                rt.anchoredPosition = Vector2.zero;
                rt.sizeDelta = new Vector2(Mathf.Clamp01(v) * w, rt.sizeDelta.y);
                bar.color = Accent;
            }
            else
            {
                float half = w * 0.5f;
                float len = Mathf.Clamp(v, -1f, 1f) * half;
                rt.anchoredPosition = new Vector2(half + Mathf.Min(0f, len), 0f);
                rt.sizeDelta = new Vector2(Mathf.Abs(len), rt.sizeDelta.y);
                bar.color = v >= 0f ? Accent : Neg;
            }
        }

        // ============================ UI builder ============================
        void Build()
        {
            var go = new GameObject("HUD Canvas", typeof(Canvas), typeof(CanvasScaler));
            go.transform.SetParent(transform, false);
            var canvas = go.GetComponent<Canvas>();
            canvas.renderMode = RenderMode.ScreenSpaceOverlay;
            canvas.sortingOrder = 10;
            var scaler = go.GetComponent<CanvasScaler>();
            scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
            scaler.referenceResolution = new Vector2(1920, 1080);
            scaler.matchWidthOrHeight = 0.5f;
            m_Root = new GameObject("Root", typeof(RectTransform));
            m_Root.transform.SetParent(go.transform, false);
            Stretch((RectTransform)m_Root.transform);

            // ---------- header (top left) ----------
            var head = PanelAt(m_Root.transform, new Vector2(0, 1), new Vector2(28, -24), new Vector2(470, 146));
            Label(head, "GAME CERDAS  -  PRAKTIKUM 14", 15, Dim, new Vector2(20, -14), new Vector2(430, 22), true);
            Label(head, "ML-Agents  Move To Target  (PPO)", 25, Color.white, new Vector2(20, -36), new Vector2(440, 34), true);
            var pill = new GameObject("ModePill", typeof(RectTransform), typeof(Image));
            pill.transform.SetParent(head, false);
            var prt = (RectTransform)pill.transform;
            prt.anchorMin = prt.anchorMax = prt.pivot = new Vector2(0, 1);
            prt.anchoredPosition = new Vector2(20, -76);
            prt.sizeDelta = new Vector2(430, 30);
            m_ModePill = pill.GetComponent<Image>();
            m_Mode = Label(prt, "", 16, Accent, new Vector2(12, -5), new Vector2(410, 22), true);
            m_ModeSub = Label(head, "", 14, Dim, new Vector2(20, -114), new Vector2(440, 22), false);

            // ---------- observation + action (left) ----------
            var obs = PanelAt(m_Root.transform, new Vector2(0, 1), new Vector2(28, -186), new Vector2(470, 420));
            Section(obs, "OBSERVATION  (5 vector)", -16);
            string[] obsNames = { "Arah target X", "Arah target Z", "Jarak ke target", "Velocity X", "Velocity Z" };
            for (int i = 0; i < 5; i++) Row(obs, obsNames[i], -52 - i * 40, out m_ObsVal[i], out m_ObsBar[i], i == 2);
            Section(obs, "ACTION  (2 continuous, -1 .. +1)", -262);
            string[] actNames = { "Move X", "Move Z" };
            for (int i = 0; i < 2; i++) Row(obs, actNames[i], -298 - i * 40, out m_ActVal[i], out m_ActBar[i], false);
            Label(obs, "Observation  ->  Policy  ->  Action  ->  Reward  ->  Learning", 13, Dim, new Vector2(20, -384), new Vector2(440, 22), false);

            // ---------- reward + episode (right) ----------
            var rew = PanelAt(m_Root.transform, new Vector2(1, 1), new Vector2(-28, -24), new Vector2(470, 502));
            Section(rew, "REWARD", -16);
            Label(rew, "Reward step ini", 15, Dim, new Vector2(20, -50), new Vector2(220, 24), false);
            m_StepReward = Label(rew, "", 17, Color.white, new Vector2(250, -48), new Vector2(200, 26), true, null, TextAnchor.UpperRight);
            Label(rew, "Cumulative reward", 15, Dim, new Vector2(20, -82), new Vector2(220, 24), false);
            m_CumReward = Label(rew, "", 24, Good, new Vector2(250, -76), new Vector2(200, 34), true, null, TextAnchor.UpperRight);
            Label(rew, "+1.0 capai target     -1.0 jatuh     -0.001 tiap step", 13, Dim, new Vector2(20, -116), new Vector2(440, 20), false);

            Section(rew, "EPISODE", -150);
            m_Episode = Label(rew, "", 16, Color.white, new Vector2(20, -184), new Vector2(240, 24), true);
            m_Steps = Label(rew, "", 15, Dim, new Vector2(250, -184), new Vector2(200, 24), false, null, TextAnchor.UpperRight);
            var track = Box(rew, new Vector2(20, -214), new Vector2(430, 6), Line);
            var fill = new GameObject("Fill", typeof(RectTransform), typeof(Image));
            fill.transform.SetParent(track, false);
            Stretch((RectTransform)fill.transform);
            m_StepFill = fill.GetComponent<Image>();
            m_StepFill.sprite = WhiteSprite();
            m_StepFill.type = Image.Type.Filled;
            m_StepFill.fillMethod = Image.FillMethod.Horizontal;
            m_StepFill.color = Accent;
            m_Params = Label(rew, "", 13, Dim, new Vector2(20, -228), new Vector2(440, 20), false);
            m_Counts = Label(rew, "", 15, Color.white, new Vector2(20, -262), new Vector2(440, 22), false);
            m_Rate = Label(rew, "", 16, Accent, new Vector2(20, -290), new Vector2(440, 24), true);
            m_Last = Label(rew, "", 14, Dim, new Vector2(20, -320), new Vector2(440, 22), false);

            Section(rew, "REWARD PER EPISODE  (30 terakhir)", -356);
            var spark = Box(rew, new Vector2(20, -428), new Vector2(430, 1), new Color(1, 1, 1, 0.25f));
            for (int i = 0; i < m_Spark.Length; i++)
            {
                var b = new GameObject("bar" + i, typeof(RectTransform), typeof(Image));
                b.transform.SetParent(spark, false);
                var rt = (RectTransform)b.transform;
                rt.anchorMin = rt.anchorMax = new Vector2(0, 0.5f);
                rt.pivot = new Vector2(0, 0);
                rt.anchoredPosition = new Vector2(i * 14.3f, 0f);
                rt.sizeDelta = new Vector2(10f, 2f);
                m_Spark[i] = b.GetComponent<Image>();
                m_Spark[i].color = Line;
            }

            // ---------- controls (bottom) ----------
            var ctl = PanelAt(m_Root.transform, new Vector2(0.5f, 0), new Vector2(0, 22), new Vector2(1240, 74));
            Label(ctl, "[WASD] gerak   [H] Heuristic   [1] Model A   [2] Model B   [T] / klik lantai = pindah target   [R] reset",
                14, new Color(0.85f, 0.9f, 0.95f), new Vector2(0, -12), new Vector2(1240, 22), false, null, TextAnchor.UpperCenter);
            Label(ctl, "[C] kamera   [V] garis observasi   [-] / [+] kecepatan   [Tab] sembunyikan HUD",
                14, new Color(0.85f, 0.9f, 0.95f), new Vector2(0, -36), new Vector2(1240, 22), false, null, TextAnchor.UpperCenter);
            m_Footer = Label(rew, "", 13, Dim, new Vector2(20, -474), new Vector2(440, 20), false);

            // ---------- toast (top centre) ----------
            var toast = PanelAt(m_Root.transform, new Vector2(0.5f, 1), new Vector2(0, -28), new Vector2(760, 50));
            m_Toast = Label(toast, "", 19, Color.white, new Vector2(0, -12), new Vector2(760, 28), true, null, TextAnchor.UpperCenter);
            toast.gameObject.SetActive(false);
        }

        static Sprite s_White;
        static Sprite WhiteSprite()
        {
            if (s_White == null) s_White = Sprite.Create(Texture2D.whiteTexture, new Rect(0, 0, 4, 4), new Vector2(0.5f, 0.5f));
            return s_White;
        }

        static void Stretch(RectTransform rt)
        {
            rt.anchorMin = Vector2.zero;
            rt.anchorMax = Vector2.one;
            rt.offsetMin = rt.offsetMax = Vector2.zero;
        }

        RectTransform PanelAt(Transform parent, Vector2 anchor, Vector2 pos, Vector2 size)
        {
            var go = new GameObject("Panel", typeof(RectTransform), typeof(Image));
            go.transform.SetParent(parent, false);
            var rt = (RectTransform)go.transform;
            rt.anchorMin = rt.anchorMax = rt.pivot = anchor;
            rt.anchoredPosition = pos;
            rt.sizeDelta = size;
            var img = go.GetComponent<Image>();
            img.color = Panel;
            img.raycastTarget = false;
            var edge = new GameObject("Edge", typeof(RectTransform), typeof(Image));
            edge.transform.SetParent(go.transform, false);
            var ert = (RectTransform)edge.transform;
            ert.anchorMin = new Vector2(0, 1);
            ert.anchorMax = new Vector2(1, 1);
            ert.pivot = new Vector2(0.5f, 1);
            ert.sizeDelta = new Vector2(0, 3);
            ert.anchoredPosition = Vector2.zero;
            var eimg = edge.GetComponent<Image>();
            eimg.color = new Color(Accent.r, Accent.g, Accent.b, 0.55f);
            eimg.raycastTarget = false;
            return rt;
        }

        RectTransform Box(Transform parent, Vector2 pos, Vector2 size, Color c)
        {
            var go = new GameObject("Box", typeof(RectTransform), typeof(Image));
            go.transform.SetParent(parent, false);
            var rt = (RectTransform)go.transform;
            rt.anchorMin = rt.anchorMax = rt.pivot = new Vector2(0, 1);
            rt.anchoredPosition = pos;
            rt.sizeDelta = size;
            var img = go.GetComponent<Image>();
            img.color = c;
            img.raycastTarget = false;
            return rt;
        }

        Text Label(Transform parent, string text, int size, Color c, Vector2 pos, Vector2 box, bool bold,
            Vector2? anchor = null, TextAnchor align = TextAnchor.UpperLeft)
        {
            var go = new GameObject("Text", typeof(RectTransform), typeof(Text));
            go.transform.SetParent(parent, false);
            var rt = (RectTransform)go.transform;
            var a = anchor ?? new Vector2(0, 1);
            rt.anchorMin = rt.anchorMax = rt.pivot = a;
            rt.anchoredPosition = pos;
            rt.sizeDelta = box;
            var t = go.GetComponent<Text>();
            t.font = bold ? m_Bold : m_Font;
            t.fontSize = size;
            t.color = c;
            t.text = text;
            t.alignment = align;
            t.horizontalOverflow = HorizontalWrapMode.Overflow;
            t.verticalOverflow = VerticalWrapMode.Overflow;
            t.raycastTarget = false;
            return t;
        }

        void Section(Transform parent, string title, float y)
        {
            Label(parent, title, 14, Accent, new Vector2(20, y), new Vector2(440, 22), true);
            Box(parent, new Vector2(20, y - 24), new Vector2(430, 1), Line);
        }

        void Row(Transform parent, string name, float y, out Text val, out Image bar, bool unipolar)
        {
            Label(parent, name, 15, Color.white, new Vector2(20, y), new Vector2(170, 24), false);
            val = Label(parent, "", 15, Accent, new Vector2(176, y), new Vector2(80, 24), true, null, TextAnchor.UpperRight);
            var track = Box(parent, new Vector2(272, y - 6), new Vector2(178, 12), Line);
            if (!unipolar) Box(track, new Vector2(88, 3), new Vector2(2, 18), new Color(1, 1, 1, 0.35f));
            var b = new GameObject("Bar", typeof(RectTransform), typeof(Image));
            b.transform.SetParent(track, false);
            var rt = (RectTransform)b.transform;
            rt.anchorMin = rt.anchorMax = new Vector2(0, 0.5f);
            rt.pivot = new Vector2(0, 0.5f);
            rt.sizeDelta = new Vector2(0, 12);
            bar = b.GetComponent<Image>();
            bar.color = Accent;
            bar.raycastTarget = false;
        }
    }
}
