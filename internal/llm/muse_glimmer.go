package llm

// Muse Glimmer (1.0 / 1.5): a dense pre/post-norm transformer with a
// repeating [local, local, local, global] hybrid attention pattern.
// Token embeddings pass through a weightless RMSNorm on the way in;
// local layers slide a window with RoPE while global layers attend full
// context with no positional encoding (NoPE); every attention output is
// scaled by a learned sigmoid gate before o_proj; post-attention and
// post-FFN norms use eps=1e-8 rather than rms_norm_eps; and final logits
// are multiplied by logit_scale before tanh softcapping.
//
// In conversation Muse Glimmer 1.5 speaks the Muse Spark Open format:
// <|begin_of_text|>, <|start|>role<|message|>...<|eot|> blocks, with
// assistant turns routed to recipients ("self" for private reasoning,
// "commentary" for updates, tool names for ATEM function calls, and
// "user" for the final reply) separated by <|eom|> within a turn.

import (
	"bytes"
	"encoding/json"
	"fmt"
	"html"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/mattn/tensai/encoding/gguf"
)

const museDefaultPostNormEps = 1e-8

// museGlimmerConfig reads Muse Glimmer's architecture metadata out of a
// GGUF file. Sliding-window layers follow the explicit pattern array
// when present, or the default 4-layer cycle ([local, local, local,
// global]) matching llama.cpp's load_swa_pattern(ml, 4).
func museGlimmerConfig(g *gguf.File, cfg *config) error {
	cfg.LogitCap, _ = g.Float("muse-glimmer.final_logit_softcapping")
	cfg.LogitScale, _ = g.Float("muse-glimmer.logit_scale")
	cfg.PostNormEps = museDefaultPostNormEps
	cfg.EmbedNorm = true
	cfg.RopeThetaSWA = cfg.RopeTheta
	if v, ok := g.Float("muse-glimmer.rope.freq_base_swa"); ok && v != 0 {
		cfg.RopeThetaSWA = v
	}
	if pat := g.Bools("muse-glimmer.attention.sliding_window_pattern"); len(pat) > 0 {
		if len(pat) != cfg.Layers {
			return fmt.Errorf("muse-glimmer states %d sliding_window_pattern entries for %d layers", len(pat), cfg.Layers)
		}
		cfg.SWAPattern = pat
		return nil
	}
	period := 4
	if n, ok := g.Int("muse-glimmer.attention.sliding_window_pattern"); ok && n > 0 {
		period = int(n)
	}
	cfg.SWAPattern = make([]bool, cfg.Layers)
	for i := range cfg.SWAPattern {
		cfg.SWAPattern[i] = (i+1)%period != 0
	}
	return nil
}

// applyMuseGlimmer normalizes a Hugging Face muse_glimmer config.json
// onto the shared runtime representation used by the GGUF loader.
func applyMuseGlimmer(cfg *config) error {
	cfg.ModelType = "muse-glimmer"
	cfg.EmbedNorm = true
	if cfg.PostNormEps == 0 {
		cfg.PostNormEps = museDefaultPostNormEps
	}
	if cfg.RopeTheta == 0 {
		cfg.RopeTheta = 500000
	}
	cfg.RopeThetaSWA = cfg.RopeTheta
	if len(cfg.LayerTypes) > 0 {
		if len(cfg.LayerTypes) != cfg.Layers {
			return fmt.Errorf("muse_glimmer config lists %d layer types for %d layers", len(cfg.LayerTypes), cfg.Layers)
		}
		cfg.SWAPattern = make([]bool, cfg.Layers)
		for i, lt := range cfg.LayerTypes {
			cfg.SWAPattern[i] = lt == "sliding_attention"
		}
		return nil
	}
	cfg.SWAPattern = make([]bool, cfg.Layers)
	for i := range cfg.SWAPattern {
		cfg.SWAPattern[i] = (i+1)%4 != 0
	}
	return nil
}

// museEsc neutralizes control sequences in caller-supplied text,
// mirroring Muse Glimmer 1.5's chat_template.jinja esc() macro.
func museEsc(s string) string {
	s = strings.ReplaceAll(s, "<|", "< |")
	s = strings.ReplaceAll(s, "<image>", "< image>")
	s = strings.ReplaceAll(s, "<video>", "< video>")
	return s
}

func museEscHeader(s string) string {
	s = museEsc(s)
	s = strings.ReplaceAll(s, "\r", " ")
	s = strings.ReplaceAll(s, "\n", " ")
	return s
}

func museEscAttr(s string) string {
	s = museEscHeader(s)
	s = strings.ReplaceAll(s, "&", "&amp;")
	s = strings.ReplaceAll(s, `"`, "&quot;")
	s = strings.ReplaceAll(s, "'", "&#39;")
	s = strings.ReplaceAll(s, "<", "&lt;")
	s = strings.ReplaceAll(s, ">", "&gt;")
	return s
}

// museCutoffDate reads the default cutoff_date from the checkpoint's
// Jinja template, falling back to Muse Glimmer 1.5's 2026-02-28.
func museCutoffDate(tpl string) string {
	if tpl != "" {
		if m := regexp.MustCompile(`cutoff_date\s*\|\s*default\('([^']*)'\)`).FindStringSubmatch(tpl); m != nil && m[1] != "" {
			return m[1]
		}
	}
	return "2026-02-28"
}

// museGlimmerSystem builds Muse Glimmer 1.5's system block: identity,
// cutoff, current date, optional caller instructions, optional ATEM tool
// definitions, reasoning strength, and the valid-recipients contract.
func museGlimmerSystem(tpl string, now time.Time, instructions string, tools []toolDef, think bool) string {
	parts := []string{
		"You are an open source large language model trained by Meta Superintelligence Labs",
		"Knowledge cutoff: " + museCutoffDate(tpl) + ".",
		"Current date: " + now.Format("2006-01-02") + ".",
	}
	if instructions != "" {
		inst := museEsc(instructions)
		inst = strings.ReplaceAll(inst, "Reasoning effort", "Reasoning strength")
		inst = strings.ReplaceAll(inst, "Reasoning Effort", "Reasoning Strength")
		inst = strings.ReplaceAll(inst, "reasoning effort", "reasoning strength")
		inst = strings.ReplaceAll(inst, "REASONING EFFORT", "REASONING STRENGTH")
		parts = append(parts, inst)
	}
	if len(tools) > 0 {
		parts = append(parts, museToolPreamble(tools))
	}
	if !strings.Contains(strings.ToLower(instructions), "reasoning strength:") {
		// low=8 when thinking is not requested, high=256 when -think is on.
		strength := "8"
		if think {
			strength = "256"
		}
		parts = append(parts, "Reasoning strength: "+strength+".")
	}
	parts = append(parts, museValidRecipients(tools))
	return strings.Join(parts, "\n\n")
}

func museValidRecipients(tools []toolDef) string {
	var b strings.Builder
	recipients := []string{`"self"`, `"commentary"`}
	b.WriteString("Use the appropriate recipient for each message:\n\n")
	b.WriteString("- \"self\": private reasoning and tool planning.\n")
	b.WriteString("- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n")
	if len(tools) > 0 {
		first := tools[0].Function.Name
		recipients = append(recipients, `"`+museEscHeader("[func_name] (e.g., "+first+")")+`"`)
		b.WriteString("- \"tool\" or \"[tool name]\": the name of the tool to call.\n")
	}
	recipients = append(recipients, `"user"`)
	b.WriteString("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n")
	b.WriteString("\n# Valid recipients: " + strings.Join(recipients, ", ") + ".")
	return b.String()
}

// museToolPreamble renders tool definitions in Muse Glimmer 1.5's ATEM
// convention, matching chat_template.jinja's render_tool_defs macro.
func museToolPreamble(tools []toolDef) string {
	var b strings.Builder
	b.WriteString("In this environment you have access to a set of tools you can use to answer the user's question.\n\n")
	b.WriteString("You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n")
	b.WriteString("<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n")
	b.WriteString("String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n")
	b.WriteString("Here are the functions available in JSONSchema format:\n")
	b.WriteString("// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas")
	for _, t := range tools {
		fn := t.Function
		nameJSON, _ := encodeJSON(fn.Name)
		descJSON, _ := encodeJSON(fn.Description)
		params := museFormatParams(fn.Parameters)
		b.WriteString("\n{\"name\": " + museEsc(string(nameJSON)) +
			", \"description\": " + museEsc(string(descJSON)) +
			", \"parameters\": " + museEsc(params) + "}")
	}
	b.WriteString("\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n")
	b.WriteString("(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n")
	b.WriteString("to=example_tool_name_1.example_function_name_1\n\n")
	b.WriteString("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n")
	b.WriteString("<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n")
	b.WriteString("</atem:invoke>\n</atem:function_calls>\n\n")
	b.WriteString("to=example_tool_name_2.example_function_name_2\n\n")
	b.WriteString("<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n")
	b.WriteString("<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n")
	b.WriteString("<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n")
	b.WriteString("</atem:invoke>\n</atem:function_calls>\n\n")
	b.WriteString("Tool Use Constraints:\n")
	b.WriteString("You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.")
	return b.String()
}

func museFormatParams(raw json.RawMessage) string {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || string(trimmed) == "null" || string(trimmed) == "{}" {
		return `{"type": "object", "properties": {}, "additionalProperties": false}`
	}
	var m map[string]json.RawMessage
	if json.Unmarshal(trimmed, &m) != nil {
		return string(trimmed)
	}
	if len(m) == 0 {
		return `{"type": "object", "properties": {}, "additionalProperties": false}`
	}
	var sb strings.Builder
	writeSpaced(&sb, trimmed)
	out := sb.String()
	if _, hasAP := m["additionalProperties"]; !hasAP && strings.HasSuffix(out, "}") {
		out = out[:len(out)-1] + `, "additionalProperties": false}`
	}
	return out
}

// museCall renders one tool call in Muse Glimmer 1.5's ATEM XML format.
func museCall(name, args string) string {
	var b strings.Builder
	b.WriteString("<atem:function_calls>\n<atem:invoke name=\"" + museEscAttr(name) + "\">\n")
	dec := json.NewDecoder(strings.NewReader(args))
	if tok, err := dec.Token(); err == nil && tok == json.Delim('{') {
		for dec.More() {
			key, err := dec.Token()
			if err != nil {
				break
			}
			k, _ := key.(string)
			var raw json.RawMessage
			if err := dec.Decode(&raw); err != nil {
				break
			}
			b.WriteString("<atem:parameter name=\"" + museEscAttr(k) + "\">")
			var s string
			if json.Unmarshal(raw, &s) == nil {
				b.WriteString(museEsc(s))
			} else {
				var sb strings.Builder
				writeSpaced(&sb, raw)
				b.WriteString(museEsc(sb.String()))
			}
			b.WriteString("</atem:parameter>\n")
		}
	}
	b.WriteString("</atem:invoke>\n</atem:function_calls>")
	return b.String()
}

// museToolResponse renders one tool result turn in Muse Glimmer 1.5's format.
func museToolResponse(name, content string) string {
	return "<|start|>tool " + museEscHeader(name) +
		"<|message|><tool_output name=\"" + museEscAttr(name) + "\">\n" +
		museEsc(content) + "\n</tool_output><|eot|>"
}

// splitMuseTurn separates a Muse Glimmer 1.5 assistant turn into private
// reasoning (messages addressed to=self) and visible/tool content
// (messages addressed to=user, to=commentary, or to=<tool>).
func splitMuseTurn(s string) (reason, rest string) {
	if !strings.Contains(s, "<|message|>") {
		return "", strings.TrimSpace(s)
	}
	var reasons, bodies []string
	for _, seg := range strings.Split(s, "<|eom|>") {
		seg = strings.TrimPrefix(seg, "<|start|>assistant")
		idx := strings.Index(seg, "<|message|>")
		if idx < 0 {
			if t := strings.TrimSpace(seg); t != "" {
				bodies = append(bodies, t)
			}
			continue
		}
		header := strings.TrimSpace(seg[:idx])
		body := seg[idx+len("<|message|>"):]
		recipient := strings.TrimPrefix(header, "to=")
		recipient = strings.TrimSpace(recipient)
		if recipient == "self" {
			if t := strings.TrimSpace(body); t != "" {
				reasons = append(reasons, t)
			}
		} else {
			if t := strings.TrimSpace(body); t != "" {
				bodies = append(bodies, t)
			}
		}
	}
	return strings.Join(reasons, "\n"), strings.Join(bodies, "\n")
}

// parseMuseToolCalls extracts ATEM function calls from a Muse Glimmer
// turn, returning the remaining visible prose and the parsed calls.
func parseMuseToolCalls(s string, tools []toolDef) (string, []toolCall) {
	const openBlock, closeBlock = "<atem:function_calls>", "</atem:function_calls>"
	if !strings.Contains(s, openBlock) {
		return s, nil
	}
	var text strings.Builder
	var calls []toolCall
	for {
		i := strings.Index(s, openBlock)
		if i < 0 {
			text.WriteString(s)
			break
		}
		text.WriteString(s[:i])
		s = s[i+len(openBlock):]
		body := s
		if j := strings.Index(s, closeBlock); j >= 0 {
			body, s = s[:j], s[j+len(closeBlock):]
		} else {
			s = ""
		}
		parsed := parseMuseInvokes(body, tools, len(calls))
		if len(parsed) == 0 {
			text.WriteString(openBlock + body)
			continue
		}
		calls = append(calls, parsed...)
	}
	return strings.TrimSpace(text.String()), calls
}

var (
	museInvokeRe = regexp.MustCompile(`<atem:invoke\s+name="([^"]+)"\s*>`)
	museParamRe  = regexp.MustCompile(`<atem:parameter\s+name="([^"]+)"\s*>`)
)

func parseMuseInvokes(body string, tools []toolDef, startIdx int) []toolCall {
	const invClose = "</atem:invoke>"
	const pClose = "</atem:parameter>"
	var calls []toolCall
	for {
		loc := museInvokeRe.FindStringSubmatchIndex(body)
		if loc == nil {
			break
		}
		name := html.UnescapeString(body[loc[2]:loc[3]])
		body = body[loc[1]:]
		invBody := body
		if j := strings.Index(body, invClose); j >= 0 {
			invBody, body = body[:j], body[j+len(invClose):]
		} else {
			body = ""
		}
		types := paramTypes(tools, name)
		var args strings.Builder
		args.WriteString("{")
		rest := invBody
		for {
			ploc := museParamRe.FindStringSubmatchIndex(rest)
			if ploc == nil {
				break
			}
			key := html.UnescapeString(rest[ploc[2]:ploc[3]])
			rest = rest[ploc[1]:]
			val := rest
			if k := strings.Index(rest, pClose); k >= 0 {
				val, rest = rest[:k], rest[k+len(pClose):]
			} else {
				rest = ""
			}
			if args.Len() > 1 {
				args.WriteString(", ")
			}
			args.WriteString(strconv.Quote(key) + ": " + xmlArgJSON(val, types[key]))
		}
		args.WriteString("}")
		idx := startIdx + len(calls)
		calls = append(calls, toolCall{
			Index:    &idx,
			ID:       fmt.Sprintf("call_%d", idx),
			Type:     "function",
			Function: callFunc{Name: name, Arguments: args.String()},
		})
	}
	return calls
}
