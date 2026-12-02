using UnityEngine;

namespace GC14
{
    /// <summary>
    /// Visual only (no effect on physics or observations): turns the visor towards the movement direction,
    /// clears the trail on teleport, and draws what the agent observes - a line to the target (direction + distance)
    /// and an arrow for its velocity. Toggle the lines with V.
    /// </summary>
    public class AgentVisual : MonoBehaviour
    {
        public static bool ShowObservation = true;

        public MoveToTargetAgent agent;
        public Transform heading;
        public TrailRenderer trail;
        public LineRenderer toTargetLine;
        public LineRenderer velocityLine;

        Rigidbody m_Rb;
        bool m_Focus;

        void Awake()
        {
            m_Rb = GetComponent<Rigidbody>();
            if (agent == null) agent = GetComponent<MoveToTargetAgent>();
            // Only the original area draws observation lines (copies made by AreaReplicator are renamed).
            m_Focus = transform.parent != null && transform.parent.name == "TrainingArea";
        }

        void OnEnable() { if (agent != null) agent.EpisodeStarted += OnEpisodeStarted; }
        void OnDisable() { if (agent != null) agent.EpisodeStarted -= OnEpisodeStarted; }

        void OnEpisodeStarted(MoveToTargetAgent a)
        {
            if (trail != null) trail.Clear();
        }

        void LateUpdate()
        {
            Vector3 v = m_Rb.linearVelocity;
            v.y = 0f;
            if (heading != null && v.sqrMagnitude > 0.04f)
                heading.rotation = Quaternion.Slerp(heading.rotation, Quaternion.LookRotation(v.normalized, Vector3.up),
                    1f - Mathf.Exp(-12f * Time.unscaledDeltaTime));

            bool show = ShowObservation && m_Focus && agent != null && agent.target != null;
            if (toTargetLine != null)
            {
                toTargetLine.enabled = show;
                if (show)
                {
                    Vector3 a = transform.position; a.y = 0.05f;
                    Vector3 b = agent.target.position; b.y = 0.05f;
                    toTargetLine.SetPosition(0, a);
                    toTargetLine.SetPosition(1, b);
                }
            }
            if (velocityLine != null)
            {
                bool showV = show && v.sqrMagnitude > 0.01f;
                velocityLine.enabled = showV;
                if (showV)
                {
                    Vector3 a = transform.position; a.y = 0.95f;
                    velocityLine.SetPosition(0, a);
                    velocityLine.SetPosition(1, a + v * 0.25f);
                }
            }
        }
    }
}
