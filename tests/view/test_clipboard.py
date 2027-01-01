"""Clipboard, source wavelengths and component reuse in the bench editor."""

import shutil

import pytest
from viewer_js import run_js

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="Node.js needed for viewer tools")


def test_clipboard_keeps_relative_poses_drafts_and_groups():
    run_js(["interaction.js"], """
const parent = {};
window.frameElement = {};
window.parent = parent;
const document = {querySelector:()=>null};
const data = {version:'v',sources:[{name:'A',entry:{name:'A',position:[0,5,0],aim:{target:'B',via:['C']}}}],
  elements:[{name:'B',entry:{name:'B',position:[30,8,2]},stack:{post:'TR30/M'}},
    {name:'C',entry:{name:'C',position:[20,7,1]}},{name:'B_copy'}]};
const draft = {position:['30','10','2'],yaw_deg:['45']};
const current = {data,enabled:true,view:'top',names:['A','B','C'],groups:[['A','B'],['C']],
  drafts:new Map([[JSON.stringify(['elements','B']),draft]])};
const saves = [], groups = [];
let message;
const action = designKeys({state:()=>current,status:m=>{message=m},
  save:(request,version)=>{assert.equal(version,'v');saves.push(request)},
  groupSelection:()=>groups.push('group'),ungroupSelection:()=>groups.push('ungroup')});
const shortcut = (key,opts={}) => handlers.keydown({key,metaKey:true,preventDefault(){},target:{},...opts});
shortcut('g');shortcut('G',{shiftKey:true});shortcut('g',{target:{closest:()=>true}});
assert.deepEqual(groups,['group','ungroup']);
shortcut('c');
assert.equal(saves.length,0);
shortcut('d');
assert.equal(saves.length,1);
const {op,items,groups:copied}=saves[0];
assert.equal(op,'paste');
assert.deepEqual(items.map(item=>item.name),['A_copy2','B_copy2','C_copy2']);
assert.deepEqual(copied,[['A_copy2','B_copy2']]);
assert.deepEqual(items.map(item=>item.position),[[0,25,0],[30,30,2],[20,27,1]]);
assert.deepEqual(items[0].entry.aim,{target:'B_copy2',via:['C_copy2']});
assert.deepEqual(items[1].entry.mount,{post:'TR30/M'});
assert.equal(items[1].entry.yaw_deg,45);
assert.deepEqual(data.elements[0].entry.position,[30,8,2]);
assert.equal(data.sources[0].entry.aim.target,'B');

// A bad selected field must not write a partial duplicate or replace the clipboard.
draft.position[1]='';
action('d');
action('c');
assert.equal(saves.length,1);
assert.match(message,/Check B position/);
current.data = {version:'v',sources:[],elements:[]};
current.names=[];
current.view='front';
shortcut('v');
assert.equal(saves.length,2);
assert.deepEqual(saves[1].items.map(i=>i.position),[[0,15,0],[30,20,2],[20,17,1]]);
assert.deepEqual(saves[1].items[0].entry.aim,{target:'B_copy',via:['C_copy']});
assert.deepEqual(saves[1].groups,[['A_copy','B_copy']]);
""")


def test_clipboard_remaps_only_owned_surfaces_and_reserves_destination_names():
    run_js(["interaction.js"], """
const source = (name,target,via) => ({name,entry:{name,position:[0,0,0],aim:{target,via}}});
const optic = (name,...faces) => ({name,entry:{name,position:[1,0,0]},surfaces:faces.map(name=>({name}))});
const data = {
  sources:[source('A','L.1.s2',['M','L.1.external']),source('B','L.1.external',['M'])],
  elements:[optic('L.1','L.1.s1','L.1.s2'),optic('M','M'),optic('L.1.external','L.1.external')],
  report:{obstacles:['L.1_copy']}
};
const names = ['A','B','L.1','M'];
const current = {data,enabled:true,view:'top',names,groups:[names],drafts:new Map()};
const action = designKeys({state:()=>current,save:request=>request,status(){}});
action('c');
const duplicate = action('d');
assert.deepEqual(duplicate.groups,[names.map(name=>name+'_copy2')]);
assert.deepEqual(duplicate.items[0].entry.aim,{target:'L.1_copy2.s2',via:['M_copy2','L.1.external']});
assert.deepEqual(duplicate.items[1].entry.aim,{target:'L.1.external',via:['M_copy2']});
assert.equal(data.sources[0].entry.aim.target,'L.1.s2');

// An existing surface and an obstacle in the destination both reserve suffixes.
current.data = {sources:[],elements:[optic('L.1_copy.s2','L.1_copy.s2'),optic('L.1.external','L.1.external')],
  report:{obstacles:['A_copy2']}};
const pasted = action('v');
assert.deepEqual(pasted.groups,[names.map(name=>name+'_copy3')]);
assert.deepEqual(pasted.items[0].entry.aim,{target:'L.1_copy3.s2',via:['M_copy3','L.1.external']});
assert.deepEqual(pasted.items[1].entry.aim,{target:'L.1.external',via:['M_copy3']});
""")


def test_cube_copy_avoids_ports_and_nearby_hardware():
    run_js(["interaction.js"], """
const data = {elements:[],sources:[],shapes:[
  {center:[110,0,90],size:[32,32,32],owner:'BS_img'},
  {center:[145,35,90],size:[35,35,35],owner:'neighbour'}]};
const items = [{entry:{name:'BS_img',position:[110,0,90]},cubeSide:25.4}];
const [x,y,z] = copyOffset(data,items,1);
assert.equal(z,0);
assert.ok(Math.min(Math.abs(x),Math.abs(y)) > 25.4);
assert.ok(Math.hypot(x-35,y-35) > 55);
assert.deepEqual(wavelengths('[488,532, 640]'),[488,532,640]);
assert.deepEqual(wavelengths('488, 532'),[488,532]);
assert.equal(wavelengths('532'),532);
assert.throws(()=>wavelengths('532,'));
""")
