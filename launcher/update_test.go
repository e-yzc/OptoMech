package main

import (
	"crypto/ed25519"
	"crypto/rand"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func signed(t *testing.T, key ed25519.PrivateKey, r release) []byte {
	t.Helper()
	payload, err := json.Marshal(r)
	if err != nil {
		t.Fatal(err)
	}
	data, err := json.Marshal(map[string][]byte{"payload": payload, "signature": ed25519.Sign(key, payload)})
	if err != nil {
		t.Fatal(err)
	}
	return data
}

func fixture(t *testing.T) (*channel, ed25519.PrivateKey) {
	t.Helper()
	pub, key, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	root := t.TempDir()
	return &channel{root, filepath.Join(root, "updates"), "", pub, release{platform, 10, strings.Repeat("a", 64)}}, key
}

func TestUpdateTrust(t *testing.T) {
	c, key := fixture(t)
	_, other := fixture(t)
	newer := release{platform, 11, strings.Repeat("b", 64)}
	for _, data := range [][]byte{
		signed(t, other, newer),
		signed(t, key, release{"wrong-platform", 11, newer.Digest}),
		signed(t, key, release{platform, 11, "../other-runtime"}),
		[]byte("invalid json"),
		make([]byte, maxManifest+1),
	} {
		if _, err := c.verify(data); err == nil {
			t.Fatal("accepted invalid update")
		}
	}
}

func TestStageAndRestart(t *testing.T) {
	c, key := fixture(t)
	next := release{platform, 12, strings.Repeat("b", 64)}
	data := signed(t, key, next)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/update-"+platform+".json" {
			t.Errorf("unexpected request %s", r.URL)
		}
		w.Write(data)
	}))
	c.base = server.URL + "/"
	path := binary(filepath.Join(c.root, next.Digest))
	if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("cached"), 0700); err != nil {
		t.Fatal(err)
	}
	notice := filepath.Join(c.root, "ready")
	c.watch(t.Context(), c.initial, notice)
	server.Close()
	if _, err := os.Stat(notice); err != nil {
		t.Fatal(err)
	}
	if got := c.cached(); len(got) != 2 || got[0] != next || got[1] != c.initial {
		t.Fatal(got)
	}
	older := release{platform, 11, strings.Repeat("c", 64)}
	oldServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Write(signed(t, key, older))
	}))
	c.base = oldServer.URL + "/"
	if err := c.check(t.Context(), c.initial); err != nil {
		t.Fatal(err)
	}
	oldServer.Close()
	if err := os.WriteFile(c.path(next), []byte("corrupt"), 0600); err != nil {
		t.Fatal(err)
	}
	if c.cached()[0] != c.initial {
		t.Fatal("failed to fall back to pinned runtime")
	}
}

func TestBrokenUpdateNeverBecomesCurrent(t *testing.T) {
	c, key := fixture(t)
	manifest := signed(t, key, release{platform, 11, strings.Repeat("c", 64)})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, ".json") {
			w.Write(manifest)
			return
		}
		fmt.Fprint(w, "partial runtime")
	}))
	defer server.Close()
	c.base = server.URL + "/"
	if err := c.check(t.Context(), c.initial); err == nil {
		t.Fatal("bad download accepted")
	}
	if c.cached()[0] != c.initial {
		t.Fatal("bad update activated")
	}
}
