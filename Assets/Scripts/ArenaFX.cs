using UnityEngine;

namespace GC14
{
    /// <summary>Visual only: flashes the floor and plays a particle burst when an episode ends.</summary>
    public class ArenaFX : MonoBehaviour
    {
        public MoveToTargetAgent agent;
        public Renderer ground;
        public ParticleSystem successBurst;
        public ParticleSystem fallBurst;

        static readonly Color k_Success = new Color(0.2f, 0.9f, 0.45f);
        static readonly Color k_Fall = new Color(1f, 0.25f, 0.2f);
        static readonly Color k_Timeout = new Color(1f, 0.7f, 0.2f);
        static readonly int k_Emission = Shader.PropertyToID("_EmissionColor");

        MaterialPropertyBlock m_Mpb;
        Color m_Flash;
        float m_FlashT;

        void Awake() => m_Mpb = new MaterialPropertyBlock();
        void OnEnable() { if (agent != null) agent.EpisodeFinished += OnFinished; }
        void OnDisable() { if (agent != null) agent.EpisodeFinished -= OnFinished; }

        void OnFinished(MoveToTargetAgent a, EpisodeResult r)
        {
            switch (r.Outcome)
            {
                case EpisodeOutcome.Success:
                    m_Flash = k_Success;
                    Burst(successBurst, a.target.position + Vector3.up * 0.3f);
                    break;
                case EpisodeOutcome.Fall:
                    m_Flash = k_Fall;
                    Burst(fallBurst, a.transform.position);
                    break;
                default:
                    m_Flash = k_Timeout;
                    break;
            }
            m_FlashT = 1f;
        }

        static void Burst(ParticleSystem ps, Vector3 pos)
        {
            if (ps == null) return;
            ps.transform.position = pos;
            ps.Play(true);
        }

        void Update()
        {
            if (ground == null || m_FlashT <= 0f) return;
            m_FlashT = Mathf.Max(0f, m_FlashT - Time.unscaledDeltaTime / 0.7f);
            ground.GetPropertyBlock(m_Mpb);
            m_Mpb.SetColor(k_Emission, m_Flash * (0.45f * m_FlashT * m_FlashT));
            ground.SetPropertyBlock(m_Mpb);
        }
    }
}
