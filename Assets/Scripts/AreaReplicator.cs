using UnityEngine;

namespace GC14
{
    /// <summary>
    /// Parallel Training Areas: clones the training area in a grid so several agents gather
    /// experience for the same policy at once. The editor uses 1 area (demo / heuristic / inference),
    /// the built player uses <see cref="playerAreas"/> (training / evaluation). Override with "-gc14areas N".
    /// </summary>
    [DefaultExecutionOrder(-100)]
    public class AreaReplicator : MonoBehaviour
    {
        public GameObject areaTemplate;
        public int editorAreas = 1;
        public int playerAreas = 16;
        public float spacing = 30f; // wide enough that neighbouring areas stay out of the overview camera

        public int AreaCount { get; private set; } = 1;

        void Awake()
        {
            int n = Application.isEditor ? editorAreas : playerAreas;
            n = Mathf.Max(1, CommandLine.GetInt("-gc14areas", n));
            AreaCount = n;
            if (areaTemplate == null || n <= 1) return;

            int cols = Mathf.CeilToInt(Mathf.Sqrt(n));
            Vector3 origin = areaTemplate.transform.position;
            for (int i = 1; i < n; i++)
            {
                var offset = new Vector3((i % cols) * spacing, 0f, (i / cols) * spacing);
                var copy = Instantiate(areaTemplate, origin + offset, areaTemplate.transform.rotation, areaTemplate.transform.parent);
                copy.name = $"{areaTemplate.name}_{i:00}";
            }
        }
    }
}
