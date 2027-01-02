// Offline check only. Eagerly evaluate the actual YAML variables once per Pod.
// This is not a kube-apiserver internal counter: binding, lazy evaluation,
// server-injected fields and the Kubernetes type adapter are not emulated.
package main

import (
	"encoding/json"
	"fmt"
	"os"
	"sort"

	"github.com/google/cel-go/cel"
)

type expression struct{ Name, Expression, MessageExpression string }
type input struct {
	Policy struct{ Variables, Validations []expression }
	Rows   []struct {
		Id    string
		Spec  map[string]any
		Score int64
	}
}

func must(err error) {
	if err != nil {
		panic(err)
	}
}

func main() {
	var data input
	must(json.NewDecoder(os.Stdin).Decode(&data))
	env, err := cel.NewEnv(cel.Variable("object", cel.DynType), cel.Variable("variables", cel.MapType(cel.StringType, cel.DynType)))
	must(err)
	build := func(expr string) cel.Program {
		ast, issues := env.Compile(expr)
		if issues.Err() != nil {
			panic(issues.Err())
		}
		prg, err := env.Program(ast, cel.EvalOptions(cel.OptTrackCost))
		must(err)
		return prg
	}
	var progs []cel.Program
	for _, v := range data.Policy.Variables {
		progs = append(progs, build(v.Expression))
	}
	rule := data.Policy.Validations[0]
	check, msg := build(rule.Expression), build(rule.MessageExpression)
	var costs []int
	errors := 0
	for _, r := range data.Rows {
		vars := map[string]any{}
		bindings := map[string]any{"object": map[string]any{"spec": r.Spec}, "variables": vars}
		total := 0
		eval := func(p cel.Program) any {
			v, d, e := p.Eval(bindings)
			if e != nil {
				panic(fmt.Sprintf("%s: %v", r.Id, e))
			}
			total += int(*d.ActualCost())
			return v.Value()
		}
		for i, p := range progs {
			vars[data.Policy.Variables[i].Name] = eval(p)
		}
		if vars["score"] != r.Score {
			errors++
		}
		if !eval(check).(bool) {
			eval(msg)
		}
		costs = append(costs, total)
	}
	sort.Ints(costs)
	n := len(costs)
	must(json.NewEncoder(os.Stdout).Encode(map[string]any{"engine": "cel-go v0.29.2, OptTrackCost, dynamic PodSpec, eager variables",
		"n": n, "score_mismatches": errors, "min": costs[0], "p50": costs[n/2], "p95": costs[n*95/100], "max": costs[n-1]}))
}
