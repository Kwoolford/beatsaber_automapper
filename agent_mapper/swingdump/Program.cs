// swingdump: every swing of a map as JSON, from BeatLeader's analyzer (MIT, github.com/BeatLeader/beatleader-analyzer).
// usage: swingdump map.zip [map2.zip ...]   -> one JSON line per difficulty
using System; using System.IO; using System.Linq; using System.Text.Json;
using beatleader_analyzer;
foreach (var path in args) {
    var map = new beatleader_parser.Parse().TryLoadZip(new MemoryStream(File.ReadAllBytes(path)));
    if (map == null) { Console.Error.WriteLine($"could not parse {path}"); continue; }
    var ratings = new Analyze().GetRating(map, "Standard");
    if (ratings == null) continue;
    foreach (var r in ratings) {
        var swings = r.SwingData.Select(s => new {
            b = s.BpmTime, c = s.Cubes[0].Type, fore = s.Forehand, dir = s.Direction,
            entry = new[] { s.EntryPosition.x, s.EntryPosition.y }, exit = new[] { s.ExitPosition.x, s.ExitPosition.y },
            rot = s.RotationAmount * 180.0, repo = s.RepositioningDistance, strain = s.AngleStrain,
            hit = s.HitDistance, reset = s.ParityErrors, ebpm = s.SwingFrequency, diff = s.SwingDiff, tech = s.SwingTech,
            linear = s.IsLinear, pattern = s.PatternType,
            cells = s.Cubes.Select(q => new[] { (double)q.X, (double)q.Y }).ToArray() });
        Console.WriteLine(JsonSerializer.Serialize(new { map = path, diff = r.Difficulty, pass = r.PassRating, tech = r.TechRating,
            linear = r.LinearPercentage, hit = r.HitDistance, swings }));
    }
}
