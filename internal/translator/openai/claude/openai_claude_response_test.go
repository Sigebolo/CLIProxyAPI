package claude

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
)

// TestConvertOpenAIResponseToClaude_StreamingToolUse_NoDuplicateBlocks
// Regression test for the DeepSeek streaming tool_use duplication bug:
// DeepSeek emits subsequent chunks with *present-but-empty* id/name fields
// (id:"", function.name:""). The old converter treated Exists() on empty
// strings as data, overwrote the accumulated ID/Name with "", and emitted a
// content_block_start for every chunk that carried a name field - producing
// 3 tool_use blocks per call (2 with empty id/name) that Claude Code renders
// as empty tool calls.
//
// Guards under test:
//  1. Empty id/name must NOT overwrite accumulated values.
//  2. content_block_start for tool_use must be emitted exactly ONCE per
//     block index, with non-empty id and name.
func TestConvertOpenAIResponseToClaude_StreamingToolUse_NoDuplicateBlocks(t *testing.T) {
	chunks := []string{
		// Chunk 1: full tool call start (id + name + args begin)
		`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_1234","type":"function","function":{"name":"probe_tool","arguments":"{"}}]},"finish_reason":null}]}`,
		// Chunk 2: DeepSeek-style continuation - present but EMPTY id/name
		`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"","arguments":"\"a\":1"}}]},"finish_reason":null}]}`,
		// Chunk 3: DeepSeek-style - another chunk with empty id, and name repeated (non-empty) 
		`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"","function":{"name":"probe_tool","arguments":"}"}}]},"finish_reason":null}]}`,
		// Chunk 4: finish
		`data: {"id":"chatcmpl-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`,
	}

	var param any
	var out []string
	for _, c := range chunks {
		out = append(out, ConvertOpenAIResponseToClaude(context.Background(), "deepseek-v4-flash-free", []byte(`{"stream":true}`), nil, []byte(c), &param)...)
	}

	// Collect content_block_start tool_use events
	type block struct {
		Type         string `json:"type"`
		Index        int    `json:"index"`
		ContentBlock struct {
			Type  string `json:"type"`
			ID    string `json:"id"`
			Name  string `json:"name"`
			Input any    `json:"input"`
		} `json:"content_block"`
	}

	var toolStarts []block
	for _, line := range out {
		// Each element is "event: content_block_start\ndata: {...}\n\n"
		if !strings.Contains(line, "event: content_block_start") {
			continue
		}
		idx := strings.Index(line, "data: ")
		if idx < 0 {
			continue
		}
		var b block
		if err := json.Unmarshal([]byte(line[idx+6:]), &b); err != nil {
			continue
		}
		if b.Type == "content_block_start" && b.ContentBlock.Type == "tool_use" {
			toolStarts = append(toolStarts, b)
		}
	}

	if len(toolStarts) != 1 {
		t.Fatalf("expected exactly 1 tool_use content_block_start, got %d: %+v", len(toolStarts), toolStarts)
	}
	got := toolStarts[0]
	if got.ContentBlock.ID != "call_1234" {
		t.Errorf("expected id kept from first chunk ('call_1234'), got %q", got.ContentBlock.ID)
	}
	if got.ContentBlock.Name != "probe_tool" {
		t.Errorf("expected name 'probe_tool', got %q", got.ContentBlock.Name)
	}
}