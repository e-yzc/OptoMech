// The picker shares preferences between designs. Store only part numbers and
// filters. Catalog descriptions, specifications and availability can change.
export function catalogPreferences(onCollectionChange) {
  const prefix = 'optomech.catalog.1.';
  const temporary = new Map();
  if (onCollectionChange) window.addEventListener('storage',event => {
    if (event.key === null || event.key === prefix+'favourites' || event.key === prefix+'recent') {
      onCollectionChange();
    }
  });
  function read(key) {
    if (temporary.has(key)) return temporary.get(key);
    try { return JSON.parse(localStorage.getItem(prefix+key)); }
    catch { return null; }
  }
  function write(key,value) {
    try {
      localStorage.setItem(prefix+key,JSON.stringify(value));
      temporary.delete(key);
    } catch { temporary.set(key,value); }
  }
  function numbers(key) {
    const values = read(key);
    return new Set(Array.isArray(values) ? values.filter(n => typeof n === 'string') : []);
  }
  function setFavourite(number,enabled) {
    const favourites = numbers('favourites');
    if (enabled) favourites.add(number);
    else favourites.delete(number);
    write('favourites',[...favourites]);
    return favourites;
  }
  function added(number) {
    const recent = numbers('recent');
    recent.delete(number);
    write('recent',[number,...recent].slice(0,12));
  }
  return {
    setFavourite,added,
    favourites:() => numbers('favourites'),
    recent:() => numbers('recent'),
    filters:() => read('filters') || {},
    saveFilters:filters => write('filters',filters)
  };
}

export function catalogScope(optics,scope,favourites,recent) {
  if (scope === 'favourites') return optics.filter(p => favourites.has(p.part_number));
  if (scope !== 'recent') return optics;
  const parts = new Map(optics.map(p => [p.part_number,p]));
  return Array.from(recent,n => parts.get(n)).filter(Boolean);
}
