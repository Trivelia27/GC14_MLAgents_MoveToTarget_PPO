using UnityEngine;

namespace GC14
{
    /// <summary>
    /// Smooth camera with four views, cycled with C:
    /// Overview (angled), Follow (behind the agent), Top-down, and All Areas (every parallel area at once).
    /// </summary>
    [RequireComponent(typeof(Camera))]
    public class CameraRig : MonoBehaviour
    {
        public enum View { Overview, Follow, TopDown, AllAreas }

        public MoveToTargetAgent focus;
        public View view = View.Overview;

        static readonly string[] k_Names = { "Overview", "Follow agent", "Top-down", "Semua area" };
        public string ViewName => k_Names[(int)view];

        Vector3 m_Pos;
        Quaternion m_Rot;
        Bounds m_AllAreas;
        bool m_HasAll;
        bool m_SceneFog;

        void Start()
        {
            m_SceneFog = RenderSettings.fog;
            ComputeAreas();
            Target(out m_Pos, out m_Rot);
            transform.SetPositionAndRotation(m_Pos, m_Rot);
        }

        void ComputeAreas()
        {
            var agents = FindObjectsByType<MoveToTargetAgent>(FindObjectsSortMode.None);
            m_HasAll = agents.Length > 1;
            if (!m_HasAll) return;
            m_AllAreas = new Bounds(agents[0].transform.parent.position, Vector3.zero);
            foreach (var a in agents) m_AllAreas.Encapsulate(a.transform.parent.position);
        }

        void Update()
        {
            if (Input.GetKeyDown(KeyCode.C))
            {
                int n = m_HasAll ? 4 : 3;
                view = (View)(((int)view + 1) % n);
            }
            if (view == View.AllAreas && !m_HasAll) view = View.Overview;
            if (m_SceneFog) RenderSettings.fog = view != View.AllAreas; // far areas would vanish in the fog
        }

        void LateUpdate()
        {
            Target(out var pos, out var rot);
            float k = 1f - Mathf.Exp(-6f * Time.unscaledDeltaTime);
            transform.SetPositionAndRotation(Vector3.Lerp(transform.position, pos, k), Quaternion.Slerp(transform.rotation, rot, k));
        }

        void Target(out Vector3 pos, out Quaternion rot)
        {
            Vector3 area = focus != null && focus.transform.parent != null ? focus.transform.parent.position : Vector3.zero;
            switch (view)
            {
                case View.Follow:
                {
                    Vector3 p = focus != null ? focus.transform.position : area;
                    p.y = 0f;
                    pos = p + new Vector3(0f, 6.5f, -6.5f);
                    rot = Quaternion.LookRotation((p + Vector3.up * 0.3f) - pos, Vector3.up);
                    break;
                }
                case View.TopDown:
                    pos = area + new Vector3(0f, 17f, -0.01f);
                    rot = Quaternion.Euler(90f, 0f, 0f);
                    break;
                case View.AllAreas:
                {
                    float size = Mathf.Max(m_AllAreas.size.x, m_AllAreas.size.z) + 12f;
                    pos = m_AllAreas.center + new Vector3(0f, size * 1.3f, -size * 0.7f); // slightly behind so the grid sits above the control bar
                    rot = Quaternion.Euler(65f, 0f, 0f);
                    break;
                }
                default:
                    pos = area + new Vector3(0f, 13.5f, -8.9f);
                    rot = Quaternion.Euler(55f, 0f, 0f);
                    break;
            }
        }
    }
}
