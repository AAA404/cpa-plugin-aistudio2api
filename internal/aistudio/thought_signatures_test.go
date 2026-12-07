package aistudio

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"reflect"
	"strings"
	"testing"
)

func TestGenerateFiltersThoughtSignaturesByResolvedModel(t *testing.T) {
	const account = "test@example.com"
	const native = "hydrogen-native-signature"
	hydrogen := Model{ID: "gemini-4-hydrogen"}
	carbon := Model{ID: "gemini-4-carbon"}
	var bodies []string
	transport := &scriptedProtectedTransport{
		attempts: []func(context.Context, GenerateRequest, RPCRequest) (*RPCResponse, error){
			func(_ context.Context, _ GenerateRequest, rpc RPCRequest) (*RPCResponse, error) {
				bodies = append(bodies, string(rpc.Body))
				parts := [][]any{makeWirePart("reply", false, native)}
				return &RPCResponse{
					StatusCode: http.StatusOK,
					Header:     http.Header{"Content-Type": {JSONProtobufContentType}},
					Body:       makeGenerateStreamBody(t, makeWireFrame(parts, 1)),
				}, nil
			},
		},
	}
	client := NewClient(ClientOptions{Protected: transport})
	defaults := GenerationDefaults{MaxOutputTokens: 8192}
	client.setModelCatalog(account, modelCatalog{
		models: []Model{hydrogen, carbon},
		entries: map[string]modelEntry{
			hydrogen.ID: {model: hydrogen, defaults: defaults},
			carbon.ID:   {model: carbon, defaults: defaults},
		},
	})
	run := func(model string, contents []Content, enabled bool) {
		t.Helper()
		events, err := client.Generate(context.Background(), GenerateRequest{
			AccountID:                           account,
			Model:                               model,
			Contents:                            contents,
			restoreModelTurns:                   true,
			filterIncompatibleThoughtSignatures: enabled,
		})
		if err != nil {
			t.Fatal(err)
		}
		for event := range events {
			if event.Kind == EventError {
				t.Fatal(event.Err)
			}
		}
	}
	user := Content{Role: RoleUser, Parts: []Part{{Text: "start"}}}
	run(hydrogen.ID, []Content{user}, true)
	continuation := []Content{
		user,
		{Role: RoleAssistant, Parts: []Part{{Text: "reply", ThoughtSignature: native}}},
		{Role: RoleUser, Parts: []Part{{Text: "continue"}}},
	}
	run(hydrogen.ID, continuation, true)
	run(carbon.ID, continuation, true)
	run(carbon.ID, continuation, false)
	if len(bodies) != 4 {
		t.Fatalf("got %d upstream requests", len(bodies))
	}
	for index, want := range []bool{false, true, false, true} {
		if got := strings.Contains(bodies[index], native); got != want {
			t.Errorf("request %d forwarded signature = %v, want %v", index+1, got, want)
		}
	}
}

func TestFilterIncompatibleThoughtSignatures(t *testing.T) {
	const hydrogen = "gemini-4-hydrogen"
	const carbon = "gemini-4-carbon"
	const hydrogenSignature = "hydrogen-native-signature"
	const carbonSignature = "carbon-native-signature"
	bare := make([]byte, 32)
	copy(bare, []byte{0x01, 0x8f, 0x3d, 0x6b, 0x5f})
	devin := base64.RawStdEncoding.EncodeToString(bare)
	vertex := "gemini#" + base64.StdEncoding.EncodeToString(bare)
	bare[4]++
	unknown := base64.StdEncoding.EncodeToString(bare)

	var history thoughtSignatureModels
	history.observe(hydrogen, Part{ThoughtSignature: hydrogenSignature})
	history.observe(carbon, Part{FunctionCall: &FunctionCall{ThoughtSignature: carbonSignature}})
	call := FunctionCall{ID: "call_123", Name: "lookup", Arguments: json.RawMessage(`{"value":"ok"}`), ThoughtSignature: devin}
	result := FunctionResult{ID: call.ID, Name: call.Name, Content: json.RawMessage(`{"ok":true}`)}
	contents := []Content{
		{Role: RoleUser, Parts: []Part{{Text: "start"}}},
		{Role: RoleAssistant, Parts: []Part{
			{Text: "prior analysis", ThoughtSignature: hydrogenSignature},
			{Text: "legacy analysis", ThoughtSignature: unknown},
			{ThoughtSignature: vertex},
			{FunctionCall: &call},
		}},
		{Role: RoleTool, Parts: []Part{{FunctionResult: &result}}},
		{Role: RoleAssistant, Parts: []Part{{Text: "current analysis", ThoughtSignature: carbonSignature}}},
	}
	filtered, changed := history.filter(carbon, contents)
	if !changed {
		t.Fatal("filter did not report a change")
	}
	wantCall := call
	wantCall.ThoughtSignature = ""
	want := []Content{
		contents[0],
		{Role: RoleAssistant, Parts: []Part{
			{Text: "prior analysis"},
			{Text: "legacy analysis", ThoughtSignature: unknown},
			{FunctionCall: &wantCall},
		}},
		contents[2], contents[3],
	}
	if !reflect.DeepEqual(filtered, want) {
		t.Fatalf("filtered history = %#v, want %#v", filtered, want)
	}
	if contents[1].Parts[0].ThoughtSignature != hydrogenSignature || call.ThoughtSignature != devin {
		t.Fatal("filter mutated the caller's history")
	}
	sameModel := []Content{contents[0], {Role: RoleAssistant, Parts: contents[1].Parts[:1]}}
	if got, changed := history.filter(hydrogen, sameModel); changed || !reflect.DeepEqual(got, sameModel) {
		t.Fatalf("same-model history changed: %#v", got)
	}
	wire, _, err := EncodeGenerateContentRequest(GenerateRequest{Model: carbon, Contents: filtered},
		GenerationDefaults{MaxOutputTokens: 8192}, RequestContext{})
	if err != nil {
		t.Fatal(err)
	}
	for _, value := range []string{hydrogenSignature, devin, vertex} {
		if strings.Contains(string(wire), value) {
			t.Fatalf("incompatible signature forwarded: %s", value)
		}
	}
	for _, value := range []string{carbonSignature, unknown, "skip_thought_signature_validator", call.ID, call.Name} {
		if !strings.Contains(string(wire), value) {
			t.Fatalf("expected wire payload to contain %q", value)
		}
	}
}

func TestModelTurnHistoryScopesRestorationToResolvedModel(t *testing.T) {
	turns := newModelTurnHistory()
	user := Content{Role: RoleUser, Parts: []Part{{Text: "start"}}}
	echo := Content{Role: RoleAssistant, Parts: []Part{{Text: "reply"}}}
	initial := []Content{user}
	turn := modelTurn{parts: []Part{{Text: "reply", ThoughtSignature: "native"}}, turnToken: "native-turn"}
	turns.store("key", "gemini-4-hydrogen", turnChain{}.tipOf(initial), turn)
	for model, wantToken := range map[string]string{"gemini-4-hydrogen": "native-turn", "gemini-4-carbon": "", "": ""} {
		contents, token, _ := turns.restore("key", model, []Content{user, echo})
		if token != wantToken || (contents[1].Parts[0].ThoughtSignature != "") != (wantToken != "") {
			t.Errorf("%q restored token %q and signature %q", model, token, contents[1].Parts[0].ThoughtSignature)
		}
	}
}
