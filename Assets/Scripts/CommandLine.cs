using System;

namespace GC14
{
    /// <summary>Tiny helper for "-flag value" command-line arguments of the player.</summary>
    public static class CommandLine
    {
        static readonly string[] s_Args = Environment.GetCommandLineArgs();

        public static bool Has(string flag) => Array.IndexOf(s_Args, flag) >= 0;

        public static string Get(string flag, string fallback = null)
        {
            int i = Array.IndexOf(s_Args, flag);
            return i >= 0 && i + 1 < s_Args.Length ? s_Args[i + 1] : fallback;
        }

        public static int GetInt(string flag, int fallback) =>
            int.TryParse(Get(flag), out int v) ? v : fallback;
    }
}
