using UnityEngine;

namespace GC14
{
    /// <summary>Visual only: floating, spinning orb, a pulsing pad and an expanding ripple under the target.</summary>
    public class TargetVisual : MonoBehaviour
    {
        public Transform orb;
        public Transform pad;
        public Renderer ripple;

        Vector3 m_OrbPos, m_PadScale, m_RippleScale;
        MaterialPropertyBlock m_Mpb;

        void Awake()
        {
            if (orb) m_OrbPos = orb.localPosition;
            if (pad) m_PadScale = pad.localScale;
            if (ripple) m_RippleScale = ripple.transform.localScale;
            m_Mpb = new MaterialPropertyBlock();
        }

        void Update()
        {
            float t = Time.unscaledTime;
            if (orb)
            {
                orb.localPosition = m_OrbPos + Vector3.up * (Mathf.Sin(t * 2.4f) * 0.08f);
                orb.localRotation = Quaternion.Euler(0f, t * 90f, 20f);
            }
            if (pad)
            {
                float s = 1f + Mathf.Sin(t * 3f) * 0.04f;
                pad.localScale = new Vector3(m_PadScale.x * s, m_PadScale.y, m_PadScale.z * s);
            }
            if (ripple)
            {
                float k = Mathf.Repeat(t * 0.8f, 1f);
                float s = 0.6f + k * 0.9f;
                ripple.transform.localScale = new Vector3(m_RippleScale.x * s, m_RippleScale.y, m_RippleScale.z * s);
                ripple.GetPropertyBlock(m_Mpb);
                m_Mpb.SetColor("_Color", new Color(0.35f, 1f, 0.6f, (1f - k) * 0.3f));
                ripple.SetPropertyBlock(m_Mpb);
            }
        }
    }
}
