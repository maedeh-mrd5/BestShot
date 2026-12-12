// Helper for tests/test_weights.py: reads {groups, weights, scoring} from stdin and prints the total scores
// computed by the web page's code (web/js/weights.js), so Python can check they equal quality_adapter.combine_group.
const path = require("path");
const W = require(path.join(__dirname, "..", "web", "js", "weights.js"));
let input = "";
process.stdin.on("data", (c) => (input += c));
process.stdin.on("end", () => {
  const { cases, scoring } = JSON.parse(input);
  const out = cases.map((c) => W.combineGroup(c.metrics, c.weights, scoring));
  process.stdout.write(JSON.stringify(out));
});
