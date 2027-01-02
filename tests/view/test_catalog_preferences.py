"""Catalog collections are shared editor preferences, separate from scene edits."""

import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for viewer tools")
STATIC = Path(__file__).parents[2] / "optomech/view/static"


def run_catalog(check):
    script = (STATIC / "bench/catalog.js").read_text() + """
import assert from 'node:assert/strict';
const storage = new Map();
const localStorage = {getItem:key=>storage.get(key) ?? null, setItem:(key,value)=>storage.set(key,value)};
const catalog = catalogPreferences();
const optics = ['A','B','C'].map(part_number=>({part_number}));
"""
    subprocess.run(["node", "--input-type=module", "-"], input=script + check, text=True, check=True)


def test_collections_follow_current_catalog_and_keep_independent_filter_state():
    run_catalog("""
const other = catalogPreferences();
catalog.setFavourite('B',true);
other.setFavourite('C',true);
const filters = {scope:'favourites',category:'lens',size:'25 mm',coat:'A',partBand:'532',partQuery:'plano'};
catalog.saveFilters(filters);
other.added('C');
other.added('B');
other.added('missing');
other.added('C');
const reopened = catalogPreferences();
const list = scope => catalogScope(optics,scope,reopened.favourites(),reopened.recent()).map(p=>p.part_number);
assert.deepEqual(list('all'),['A','B','C']);
assert.deepEqual(list('favourites'),['B','C']);
assert.deepEqual(list('recent'),['C','B']);
assert.deepEqual(reopened.filters(),filters);
other.setFavourite('B',false);
assert.deepEqual(list('favourites'),['C']);
for (let i=0;i<20;i++) catalog.added(String(i));
assert.equal(reopened.recent().size,12);
assert.equal([...reopened.recent()].at(-1),'8');
""")


def test_catalog_corrupt_or_unavailable_storage():
    run_catalog("""
localStorage.getItem = () => '{';
assert.deepEqual(catalog.filters(),{});
assert.equal(catalog.recent().size,0);
localStorage.getItem = localStorage.setItem = () => { throw new Error('Storage disabled'); };
catalog.setFavourite('A',true);
catalog.added('B');
catalog.saveFilters({partQuery:'lens'});
assert.ok(catalog.favourites().has('A'));
assert.ok(catalog.recent().has('B'));
assert.equal(catalog.filters().partQuery,'lens');
""")


def test_restore_current_filter_options_and_drop_unknown_values():
    picker = (STATIC / "bench/picker.js").read_text()
    helpers = picker[picker.index("function size(p)"):picker.index("export function picker")]
    restore = picker[picker.index("function setFilters("):picker.index("function openAnalysis(")]
    run_catalog(helpers + restore + """
const nodes = {}, $ = id=>nodes[id] ??= {
  value:'',replaceChildren(first){this.value = first.value;}
};
let favourites, recent, scope, category;
const option = (value,text)=>({value,text});
Object.assign(optics[0],{kind:'lens',diameter:25,coating:'A'});
Object.assign(optics[1],{kind:'mirror',diameter:50,coating:'B'});
Object.assign(optics[2],{kind:'lens',diameter:10,coating:'A'});
const saved = {category:'lens',size:'Ø 25 mm',coat:'A',partBand:'532',partQuery:'plano',scope:'recent'};
catalog.saveFilters(saved);
restoreFilters();
assert.equal(scope,'recent');
for (const id of ['category','size','coat','partBand','partQuery']) assert.equal($(id).value,saved[id]);
catalog.saveFilters({...saved,size:'Ø 50 mm',coat:'B',scope:'unknown'});
restoreFilters();
assert.equal(scope,'all');
assert.equal($('size').value,'');
assert.equal($('coat').value,'');
""")


def test_only_successful_catalog_placements_enter_recent():
    picker = (STATIC / "bench/picker.js").read_text()
    submit = picker[picker.index("function partError(message)"):picker.index("async function open(next,item)")]
    run_catalog("""
const nodes = {}, $ = id=>nodes[id] ??= {value:'name',querySelectorAll:()=>[]};
const reference = {value:''};
const api = {setIssues() {}};
let replacement = null, mode = 'optic', busy = false, selected = optics[0], successful;
const save = async () => successful, version = 1, number = () => 0, position = () => [0,0,0];
""" + submit + """
const add = () => $('partForm').onsubmit({preventDefault(){}});
await add();
assert.equal(catalog.recent().size,0);
successful = true;
await add();
assert.deepEqual([...catalog.recent()],['A']);
selected = optics[1];
mode = 'monitor';
await add();
assert.deepEqual([...catalog.recent()],['A']);
""")


def test_open_catalog_receives_changes_and_stale_star_click_keeps_intended_state():
    run_catalog("""
let notify;
const window = {addEventListener(type,fn){ assert.equal(type,'storage'); notify=fn; }};
let updates=0, favourites, recent;
const open = catalogPreferences(() => {
  updates++;
  favourites = open.favourites();
  recent = open.recent();
});
catalog.setFavourite('A',true);
// Before the storage event arrives, clicking a visibly empty star still means add.
open.setFavourite('A',true);
assert.ok(catalog.favourites().has('A'));
notify({key:'optomech.catalog.1.favourites'});
assert.deepEqual([...favourites],['A']);
catalog.added('B');
notify({key:'optomech.catalog.1.recent'});
assert.deepEqual([...recent],['B']);
notify({key:'optomech.catalog.1.filters'});
assert.equal(updates,2);
storage.clear();
notify({key:null});
assert.equal(favourites.size+recent.size,0);
""")


def test_replacement_submits_opening_only_for_adjustable_iris():
    picker = (STATIC / "bench/picker.js").read_text()
    submit = picker[picker.index("function partError(message)"):picker.index("async function open(next,item)")]
    run_catalog("""
const nodes = {}, $ = id=>nodes[id] ??= {};
let busy=false, mode='optic', selected={part_number:'ID12/M'}, version=1;
const replacement={name:'stop'}, api={canReplace:()=>true,setIssues() {}};
const sent=[], save=async req=>{sent.push(req);return true;};
""" + submit + """
const submit = () => $('partForm').onsubmit({preventDefault(){}});
$('specific').querySelectorAll=()=>[{id:'opening',valueAsNumber:4}];
await submit();
selected={part_number:'P500K'};
$('specific').querySelectorAll=()=>[];
await submit();
assert.deepEqual(sent,[{op:'replace',name:'stop',part:'ID12/M',opening:4},{op:'replace',name:'stop',part:'P500K'}]);
""")


def test_lens_filter_and_numeric_sort_keep_unknowns_last():
    picker = (STATIC / "bench/picker.js").read_text()
    run_catalog(picker[picker.index("function matchesFocalLength"):picker.index("export function picker")] + """
const parts = [null,100,25,-25].map(efl=>({kind:'lens',efl}));
assert.equal(parts.filter(p=>matchesFocalLength(p,25,25)).length,1);
assert.equal(parts.filter(p=>matchesFocalLength(p,-25,25)).length,2);
assert.equal(parts.filter(p=>matchesFocalLength(p,NaN,25)).length,2);
assert.equal(matchesFocalLength({kind:'mirror',efl:25},10,30),false);
sortParts(parts,'efl');
assert.deepEqual(parts.map(p=>p.efl),[-25,25,100,null]);
sortParts(parts,'-efl');
assert.deepEqual(parts.map(p=>p.efl),[100,25,-25,null]);
""")


def test_preview_rechecks_acknowledgment_when_candidate_changes():
    picker = (STATIC / "bench/picker.js").read_text()
    run_catalog(picker[picker.index("  let reviewId"):picker.index("  $('specific').oninput")] + """
const nodes={}, $=id=>nodes[id]??={
  querySelector(){return null}, replaceChildren(...items){this.items=items}, append(item){this.items.push(item)}
};
const h=(tag,attrs,...kids)=>({tag,attrs,kids}), parts=[], version=1, busy=false;
const selected={part_number:'A'}, replacement={name:'iris',entry:{}};
let run, resolve;
const setTimeout=f=>{run=f}, clearTimeout=()=>{}, getJSON=()=>new Promise(done=>{resolve=done});
reviewReplacement();
const initial=run();
resolve([{field:'opening',before:10,after:5,requires_ack:true}]);
await initial;
const box=$('replacementChanges');
assert.equal(box.items[1].kids[0].attrs.required,'');
reviewReplacement();
assert.equal(box.items.length,0);
assert.equal($('partSubmit').disabled,true);
const stale=run();
reviewReplacement();
resolve([]);
await stale;
assert.equal($('partSubmit').disabled,true);
const latest=run();
resolve([{field:'part',before:'B',after:'A',requires_ack:false}]);
await latest;
assert.equal($('partSubmit').disabled,false);
assert.equal(box.items.length,1);
""")
