package main

import (
	"crypto/sha256"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestRejectBeforeInstalling(t *testing.T) {
	for _, status := range []int{200, 404} {
		root := t.TempDir()
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(status)
			fmt.Fprint(w, "truncated")
		}))
		_, err := install(t.Context(), root, server.URL, strings.Repeat("0", 64), func(int64, int64) {})
		server.Close()
		if err == nil {
			t.Fatal("accepted invalid runtime")
		}
		if items, err := os.ReadDir(root); err != nil || len(items) != 0 {
			t.Fatal("partial installation left behind")
		}
	}
}

func TestOfflineCache(t *testing.T) {
	root := t.TempDir()
	hash := fmt.Sprintf("%x", sha256.Sum256([]byte("fixture")))
	path := binary(filepath.Join(root, hash))
	if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("fixture"), 0700); err != nil {
		t.Fatal(err)
	}
	got, err := install(t.Context(), root, "invalid:", hash, nil)
	if err != nil || got != path {
		t.Fatalf("cache miss: %s %v", got, err)
	}
}

func TestProgress(t *testing.T) {
	page := new(startup)
	page.progress(25, 100)
	r := httptest.NewRequest("GET", "/", nil)
	w := httptest.NewRecorder()
	page.ServeHTTP(w, r)
	if !strings.Contains(w.Body.String(), "25%") {
		t.Fatal(w.Body.String())
	}
	page.ready.Store(true)
	w = httptest.NewRecorder()
	page.ServeHTTP(w, r)
	if w.Code != 200 || !strings.Contains(w.Body.String(), "Open in browser") {
		t.Fatal("expected an optional browser link without a redirect")
	}
}
