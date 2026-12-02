using System;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;
using UnityEngine;

namespace GC14
{
    public enum EpisodeOutcome { Success, Fall, Timeout }

    /// <summary>Summary of one finished episode (used by HUD, self-test and evaluation).</summary>
    public struct EpisodeResult
    {
        public EpisodeOutcome Outcome;
        public int Steps;
        public float Reward;
        public float StartDistance;
        public float PathLength;
        /// <summary>Straight-line distance from the spawn point to where the episode ended.</summary>
        public float Displacement;
        public float ActionChangePerDecision;
        /// <summary>Speed observed on the first step of the episode (should be ~0: velocity is reset).</summary>
        public float StartSpeed;
    }

    /// <summary>Scripted heuristic policies used by the automated heuristic self-test.</summary>
    public enum ScriptedPolicy { Keyboard, Seek, RunOffEdge, Idle }

    /// <summary>
    /// Praktikum 14 agent: moves on a platform towards a target using two continuous actions.
    /// Observation (5): target direction X, target direction Z, distance to target, velocity X, velocity Z.
    /// Action (2, continuous -1..1): move X, move Z.
    /// Reward: +1 reach target, -1 fall off the arena, step penalty every step.
    /// Episode ends on success, fall, or MaxStep.
    /// </summary>
    [RequireComponent(typeof(Rigidbody))]
    public class MoveToTargetAgent : Agent
    {
        [Header("Scene references")]
        public Transform target;

        [Header("Movement")]
        [Tooltip("Force applied per unit of action.")]
        public float moveForce = 12f;
        [Tooltip("Used only to normalise the velocity observation.")]
        public float maxSpeed = 8f;

        [Header("Arena")]
        [Tooltip("Agent and target spawn inside [-spawnRange, spawnRange] on X and Z (local to the area).")]
        public float spawnRange = 4f;
        public float minSpawnDistance = 2.5f;
        [Tooltip("Local Y below which the agent counts as fallen.")]
        public float fallHeight = -1f;
        [Tooltip("Local Y of the agent centre at spawn (half of its 0.8 size: resting on the ground).")]
        public float spawnHeight = 0.4f;
        [Tooltip("Used only to normalise the distance observation (diagonal of the 10x10 arena).")]
        public float maxDistance = 14.15f;

        [Header("Reward (overridable from the training YAML via environment_parameters)")]
        public float reachReward = 1f;
        public float fallPenalty = -1f;
        public float stepPenalty = -0.001f;

        /// <summary>Optional source of (agentPos, targetPos) pairs, used by evaluation so every model sees the same scenarios.</summary>
        public static Func<(Vector3 agent, Vector3 target)> ScenarioSource;

        public ScriptedPolicy scriptedPolicy = ScriptedPolicy.Keyboard;

        public event Action<MoveToTargetAgent, EpisodeResult> EpisodeFinished;
        public event Action<MoveToTargetAgent> EpisodeStarted;

        // Live values for the HUD.
        public readonly float[] LastObservation = new float[5];
        public readonly float[] LastAction = new float[2];
        public int EpisodeCount { get; private set; }
        public int SuccessCount { get; private set; }
        public int FallCount { get; private set; }
        public int TimeoutCount { get; private set; }
        public EpisodeResult? LastResult { get; private set; }
        public float EpisodeReward => m_EpisodeReward;
        /// <summary>Reward received during the most recent agent step (HUD only).</summary>
        public float LastStepReward { get; private set; }
        public int DecisionPeriod => m_Requester != null ? m_Requester.DecisionPeriod : 1;

        Rigidbody m_Rb;
        DecisionRequester m_Requester;
        bool m_EpisodeRunning;
        bool m_EpisodeConcluded;
        float m_EpisodeReward;
        int m_LastStep;
        float m_StartDistance;
        float m_PathLength;
        Vector3 m_StartPos;
        Vector3 m_LastPos;
        float m_ActionDeltaSum;
        float m_StartSpeed;
        int m_RewardStep = -1;
        readonly float[] m_PrevAction = new float[2];

        public override void Initialize()
        {
            m_Rb = GetComponent<Rigidbody>();
            m_Requester = GetComponent<DecisionRequester>();

            // Training A/B use the same build; the YAML decides these values.
            var p = Academy.Instance.EnvironmentParameters;
            stepPenalty = p.GetWithDefault("step_penalty", stepPenalty);
            MaxStep = Mathf.RoundToInt(p.GetWithDefault("max_step", MaxStep));
            if (m_Requester != null)
                m_Requester.DecisionPeriod = Mathf.Max(1, Mathf.RoundToInt(p.GetWithDefault("decision_period", m_Requester.DecisionPeriod)));
        }

        public override void OnEpisodeBegin()
        {
            // Episode ended by MaxStep (no success/fall) -> timeout. The Academy also force-resets every agent once
            // before the first step; that reset has no steps and is not an episode.
            if (m_EpisodeRunning && !m_EpisodeConcluded && m_LastStep > 0)
                Finish(EpisodeOutcome.Timeout);

            m_Rb.linearVelocity = Vector3.zero;
            m_Rb.angularVelocity = Vector3.zero;

            Vector3 agentPos, targetPos;
            if (ScenarioSource != null)
            {
                (agentPos, targetPos) = ScenarioSource();
            }
            else
            {
                agentPos = RandomPoint();
                do { targetPos = RandomPoint(); }
                while (Vector2.Distance(new Vector2(agentPos.x, agentPos.z), new Vector2(targetPos.x, targetPos.z)) < minSpawnDistance);
            }

            transform.localPosition = new Vector3(agentPos.x, spawnHeight, agentPos.z);
            transform.localRotation = Quaternion.identity;
            target.localPosition = new Vector3(targetPos.x, 0.5f, targetPos.z);
            m_Rb.position = transform.position;
            m_Rb.rotation = transform.rotation;

            m_EpisodeRunning = true;
            m_EpisodeConcluded = false;
            m_EpisodeReward = 0f;
            m_LastStep = 0;
            m_StartDistance = FlatDistance();
            m_PathLength = 0f;
            m_LastPos = transform.localPosition;
            m_StartPos = transform.localPosition;
            m_ActionDeltaSum = 0f;
            m_PrevAction[0] = m_PrevAction[1] = 0f;
            EpisodeStarted?.Invoke(this);
        }

        Vector3 RandomPoint() =>
            new Vector3(UnityEngine.Random.Range(-spawnRange, spawnRange), 0f, UnityEngine.Random.Range(-spawnRange, spawnRange));

        float FlatDistance()
        {
            var d = target.localPosition - transform.localPosition;
            d.y = 0f;
            return d.magnitude;
        }

        public override void CollectObservations(VectorSensor sensor)
        {
            Vector3 toTarget = target.localPosition - transform.localPosition;
            toTarget.y = 0f;
            float dist = toTarget.magnitude;
            Vector3 dir = dist > 1e-4f ? toTarget / dist : Vector3.zero;
            Vector3 v = m_Rb.linearVelocity;

            LastObservation[0] = dir.x;                                   // arah relatif target X
            LastObservation[1] = dir.z;                                   // arah relatif target Z
            LastObservation[2] = Mathf.Clamp01(dist / maxDistance);       // jarak ke target (ternormalisasi)
            LastObservation[3] = Mathf.Clamp(v.x / maxSpeed, -1f, 1f);    // velocity X
            LastObservation[4] = Mathf.Clamp(v.z / maxSpeed, -1f, 1f);    // velocity Z

            for (int i = 0; i < LastObservation.Length; i++)
                sensor.AddObservation(LastObservation[i]);
        }

        public override void OnActionReceived(ActionBuffers actions)
        {
            var ca = actions.ContinuousActions;
            float moveX = Mathf.Clamp(ca[0], -1f, 1f);
            float moveZ = Mathf.Clamp(ca[1], -1f, 1f);
            LastAction[0] = moveX;
            LastAction[1] = moveZ;

            if (m_LastStep == 0) m_StartSpeed = m_Rb.linearVelocity.magnitude;
            m_ActionDeltaSum += Mathf.Abs(moveX - m_PrevAction[0]) + Mathf.Abs(moveZ - m_PrevAction[1]);
            m_PrevAction[0] = moveX;
            m_PrevAction[1] = moveZ;

            Reward(stepPenalty);
            m_LastStep = StepCount;

            Vector3 pos = transform.localPosition;
            m_PathLength += Vector2.Distance(new Vector2(pos.x, pos.z), new Vector2(m_LastPos.x, m_LastPos.z));
            m_LastPos = pos;

            if (pos.y < fallHeight)
            {
                // Check the fall before applying force: a force queued now would leak into the next episode.
                Reward(fallPenalty);
                Conclude(EpisodeOutcome.Fall);
                return;
            }

            m_Rb.AddForce(new Vector3(moveX, 0f, moveZ) * moveForce, ForceMode.Force);
        }

        void OnTriggerEnter(Collider other)
        {
            if (!m_EpisodeRunning || m_EpisodeConcluded || other.transform != target) return;
            Reward(reachReward);
            Conclude(EpisodeOutcome.Success);
        }

        void Reward(float r)
        {
            AddReward(r);
            m_EpisodeReward += r;
            if (m_RewardStep != StepCount) { m_RewardStep = StepCount; LastStepReward = 0f; }
            LastStepReward += r;
        }

        void Conclude(EpisodeOutcome outcome)
        {
            m_EpisodeConcluded = true;
            Finish(outcome);
            EndEpisode();
        }

        void Finish(EpisodeOutcome outcome)
        {
            int decisions = Mathf.Max(1, Mathf.CeilToInt(m_LastStep / (float)DecisionPeriod));
            var result = new EpisodeResult
            {
                Outcome = outcome,
                Steps = m_LastStep,
                Reward = m_EpisodeReward,
                StartDistance = m_StartDistance,
                PathLength = m_PathLength,
                Displacement = Vector2.Distance(new Vector2(m_StartPos.x, m_StartPos.z), new Vector2(m_LastPos.x, m_LastPos.z)),
                ActionChangePerDecision = m_ActionDeltaSum / decisions,
                StartSpeed = m_StartSpeed,
            };

            EpisodeCount++;
            if (outcome == EpisodeOutcome.Success) SuccessCount++;
            else if (outcome == EpisodeOutcome.Fall) FallCount++;
            else TimeoutCount++;
            LastResult = result;

            // Extra curves in TensorBoard next to Environment/Cumulative Reward.
            var stats = Academy.Instance.StatsRecorder;
            stats.Add("MoveToTarget/SuccessRate", outcome == EpisodeOutcome.Success ? 1f : 0f);
            stats.Add("MoveToTarget/FallRate", outcome == EpisodeOutcome.Fall ? 1f : 0f);
            if (outcome == EpisodeOutcome.Success)
                stats.Add("MoveToTarget/StepsToTarget", m_LastStep);

            EpisodeFinished?.Invoke(this, result);
        }

        /// <summary>Sets the Decision Requester period (a trained model must run with the period it was trained with).</summary>
        public void SetDecisionPeriod(int period)
        {
            if (m_Requester == null) m_Requester = GetComponent<DecisionRequester>();
            if (m_Requester != null) m_Requester.DecisionPeriod = Mathf.Max(1, period);
        }

        /// <summary>Starts a new episode without recording the current one (demo key R / evaluation start).</summary>
        public void RestartEpisode()
        {
            m_EpisodeRunning = false;
            EndEpisode();
        }

        /// <summary>Moves the target to a chosen spot (demo: mouse click), clamped inside the arena.</summary>
        public void RelocateTargetTo(Vector3 localPos)
        {
            float lim = spawnRange + 0.5f;
            target.localPosition = new Vector3(Mathf.Clamp(localPos.x, -lim, lim), 0.5f, Mathf.Clamp(localPos.z, -lim, lim));
        }

        /// <summary>Teleports the target to a new random spot mid-episode (demo key T).</summary>
        public void RelocateTarget()
        {
            Vector3 p;
            do { p = RandomPoint(); }
            while (Vector2.Distance(new Vector2(p.x, p.z), new Vector2(transform.localPosition.x, transform.localPosition.z)) < minSpawnDistance);
            target.localPosition = new Vector3(p.x, 0.5f, p.z);
        }

        public override void Heuristic(in ActionBuffers actionsOut)
        {
            var ca = actionsOut.ContinuousActions;
            float x = 0f, z = 0f;
            switch (scriptedPolicy)
            {
                case ScriptedPolicy.Keyboard:
                    x = Input.GetAxisRaw("Horizontal"); // A/D or Left/Right
                    z = Input.GetAxisRaw("Vertical");   // W/S or Up/Down
                    break;
                case ScriptedPolicy.Seek:
                {
                    // Head to the target, braking with the current velocity (a simple P-D controller).
                    Vector3 to = target.localPosition - transform.localPosition;
                    Vector3 v = m_Rb.linearVelocity;
                    x = to.x * 1.5f - v.x * 0.6f;
                    z = to.z * 1.5f - v.z * 0.6f;
                    break;
                }
                case ScriptedPolicy.RunOffEdge:
                    // Push along X away from the target until the agent falls off the edge.
                    x = target.localPosition.x >= transform.localPosition.x ? -1f : 1f;
                    break;
                case ScriptedPolicy.Idle:
                    break;
            }
            ca[0] = Mathf.Clamp(x, -1f, 1f);
            ca[1] = Mathf.Clamp(z, -1f, 1f);
        }
    }
}
