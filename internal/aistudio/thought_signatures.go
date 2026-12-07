package aistudio

import (
	"crypto/sha256"
	"encoding/base64"
	"slices"
	"strings"
	"sync"
)

const thoughtSignatureModelLimit = 8192

// thoughtSignatureModels remembers the models that issued signatures on this
// process. Only digests are retained. The ring bounds the number of records.
type thoughtSignatureModels struct {
	mu     sync.RWMutex
	models map[[sha256.Size]byte]string
	order  [][sha256.Size]byte
	next   int
}

func (history *thoughtSignatureModels) observe(model string, part Part) {
	history.remember(model, part.ThoughtSignature)
	if part.FunctionCall != nil {
		history.remember(model, part.FunctionCall.ThoughtSignature)
	}
}

func (history *thoughtSignatureModels) remember(model, signature string) {
	if model == "" || signature == "" || signature == "skip_thought_signature_validator" ||
		signature == "context_engineering_is_the_way_to_go" {
		return
	}
	digest := sha256.Sum256([]byte(signature))
	history.mu.Lock()
	defer history.mu.Unlock()
	if history.models == nil {
		history.models = make(map[[sha256.Size]byte]string)
	}
	if _, exists := history.models[digest]; exists {
		return
	}
	if len(history.order) == thoughtSignatureModelLimit {
		delete(history.models, history.order[history.next])
		history.order[history.next] = digest
		history.next = (history.next + 1) % thoughtSignatureModelLimit
	} else {
		history.order = append(history.order, digest)
	}
	history.models[digest] = model
}

func (history *thoughtSignatureModels) incompatible(model, signature string) bool {
	if signature == "" {
		return false
	}
	if vertexThoughtSignature(signature) {
		return true
	}
	digest := sha256.Sum256([]byte(signature))
	history.mu.RLock()
	source := history.models[digest]
	history.mu.RUnlock()
	return source != "" && source != model
}

// Devin Gemini and Vertex AI emit the same bare Tink envelope documented by
// CLIProxyAPI. Match the known key ID as well as the prefix type so an arbitrary
// opaque signature starting with the same byte is not mistaken for Vertex.
func vertexThoughtSignature(signature string) bool {
	signature = strings.TrimPrefix(strings.TrimPrefix(signature, "gemini#"), "google#")
	if len(signature) < 28 || signature[0] != 'A' {
		return false
	}
	var prefix [6]byte
	if _, err := base64.StdEncoding.Decode(prefix[:], []byte(signature[:8])); err != nil {
		return false
	}
	return [5]byte(prefix[:5]) == [5]byte{0x01, 0x8f, 0x3d, 0x6b, 0x5f}
}

// filter leaves visible content and tool-call pairs intact. The existing wire
// encoders supply a compatibility signature to unsigned tool calls as needed.
func (history *thoughtSignatureModels) filter(model string, contents []Content) ([]Content, bool) {
	var filtered []Content
	for contentIndex, content := range contents {
		if content.Role != RoleAssistant {
			continue
		}
		var parts []Part
		for partIndex, part := range content.Parts {
			dropPartSignature := history.incompatible(model, part.ThoughtSignature)
			dropCallSignature := part.FunctionCall != nil && history.incompatible(model, part.FunctionCall.ThoughtSignature)
			if !dropPartSignature && !dropCallSignature {
				if parts != nil {
					parts = append(parts, part)
				}
				continue
			}
			if parts == nil {
				parts = append(make([]Part, 0, len(content.Parts)), content.Parts[:partIndex]...)
			}
			if dropPartSignature {
				part.ThoughtSignature = ""
			}
			if dropCallSignature {
				call := *part.FunctionCall
				call.ThoughtSignature = ""
				part.FunctionCall = &call
			}
			if !part.empty() {
				parts = append(parts, part)
			}
		}
		if parts != nil {
			if filtered == nil {
				filtered = slices.Clone(contents)
			}
			filtered[contentIndex].Parts = parts
		}
	}
	if filtered == nil {
		return contents, false
	}
	return slices.DeleteFunc(filtered, func(content Content) bool {
		return content.Role == RoleAssistant && len(content.Parts) == 0
	}), true
}
