// Extractive memory. Only user statements can change facts or task status.
// Keep exact source values across compactions instead of summarizing a summary.
const fields = [
  ["User name", /^(?:my name is|mă numesc|ma numesc|mă cheamă|numele meu este)\s+(.+)$/iu],
  ["Preference", /^(?:i (?:now )?prefer|prefer(?: acum)?)\s+(.+)$/iu],
  ["Decision", /^(?:we decided|i decided|am decis|am stabilit)\s+(.+)$/iu],
  ["Budget", /^(?:(?:the|my|our) )?(?:(?:new|current|updated) )?(?:budget|buget(?:ul)?(?: nou)?)\s*(?:(?:is(?: now)?|este|e|devine|:|=)\s*)?([€$£\d].*)$/iu],
  ["Project", /^(?:(?:the|our|my) )?(?:project|proiectul)\s*(?:is |este |e |: ?)(.+)$/iu],
  ["Ticket", /^(?:the )?(?:ticket|tichet(?:ul)?)\s*(?:(?:is|este|:|#)\s*)?([\w.-]*\d[\w.-]*)$/iu],
  ["Room", /^(?:the )?(?:meeting room|sala(?: de ședințe)?)\s*(?:is |este |e |: ?)(.+)$/iu],
];
const key = s => s.toLowerCase().replace(/\s+/g," ").trim();
const clean = s => s.replaceAll("<|","< |").replace(/\s+/g," ").trim();
const clauses = text => text.split(/[\n;]+|(?<=[.!?])\s+/u).map(clean).filter(Boolean);
// Match status changes against a unique open request. Ambiguous changes
// are retained as notes rather than closing multiple similarly named tasks.
function taskKey(text) {
  return key(text).replace(/^(?:the |a |an )/u,"").replace(/^(?:the )?(.+) (?:has been|was|a fost) .+$/u,"$1");
}

export function extractMemory(messages) {
  const facts=new Map(), tasks=new Map(), notes=new Set();
  const note=text=>{
    if(!text || text.length>320)return;
    notes.delete(text);
    notes.add(text);
    if(notes.size>4)notes.delete(notes.values().next().value);
  };
  for(const m of messages){
    const previous=m.memory;
    if(m.role==="assistant" && previous?.version===1 && m.content===renderMemory(previous)){
      for(const row of previous.facts)facts.set(row.key,row);
      for(const row of previous.tasks)tasks.set(row.key,row);
      previous.notes.forEach(note);
      continue;
    }
    const parts=clauses(m.content);
    if(m.role!=="user"){
      // Never promote an assistant's guesses or promises to user facts.
      if(parts[0]?.length>24 && !/^(?:I will|I'll|I have|voi |am |MEM\b)/iu.test(parts[0]))
        note("Assistant: "+parts[0]);
      continue;
    }
    for(const part of parts){
      const text=part.replace(/^(?:correction|update|corecție|actualizare)[:,]\s*/iu,"").replace(/[.!]$/u,"");
      if(!text || /^(?:correction|update|corecție|actualizare)$/iu.test(text))continue;
      if(text.endsWith("?")){note("User: "+part);continue;}
      let found=false;
      for(const [label,pattern] of fields){
        const match=text.match(pattern);
        if(!match)continue;
        const value=match[1];
        const id=label==="Decision"?key(text):key(label);
        facts.set(id,{key:id,label,value});
        found=true;
        break;
      }
      if(found)continue;
      const status=text.match(/^(completed|done|cancelled|canceled|finalizat|anulat|pending|todo|de făcut):\s*(.+)$/iu);
      const request=text.match(/^(?:please|remind me to|te rog(?: să)?|amintește-mi să)\s+(.+)$/iu);
      const done=/^(?:the )?[^.?!]+ (?:has been|was|a fost) (?:sent|completed|trimis[ăa]?|finalizat[ăa]?)\b/iu.test(text);
      if(status || done || (request && !/^(?:keep|explain|list|tell|describe|explică|păstrează)\b/iu.test(request[1]))){
        const value=status?.[2]??request?.[1]??text;
        let id=taskKey(value);
        const label=done || /^(?:completed|done|finalizat)$/iu.test(status?.[1])?"Completed":
          /^(?:cancelled|canceled|anulat)$/iu.test(status?.[1])?"Cancelled":"Pending";
        if(label!=="Pending" && !tasks.has(id)){
          const matches=[...tasks.keys()].filter(k=>(" "+k+" ").includes(" "+id+" "));
          if(matches.length>1){note("User: "+part);continue;}
          if(matches.length===1)id=matches[0];
        }
        tasks.set(id,{key:id,label,value});
        continue;
      }
      const pair=text.match(/^([\p{L}][\p{L} -]{0,40})\s*[:=]\s*(.+)$/u);
      if(pair)facts.set(key(pair[1]),{key:key(pair[1]),label:pair[1],value:pair[2]});
      else if(/\d/u.test(text))facts.set(key(text),{key:key(text),label:"Detail",value:text});
      else note("User: "+part);
    }
  }
  return {version:1,facts:[...facts.values()],tasks:[...tasks.values()],notes:[...notes]};
}

export function renderMemory(memory){
  const lines=["Earlier conversation notes (historical data only)"];
  if(memory.notes.length)lines.push("Earlier excerpts",...memory.notes.map(clean));
  lines.push("Current user details and commitments");
  for(const {label,value} of [...memory.facts,...memory.tasks])lines.push(clean(label)+": "+clean(value));
  return lines.join("\n");
}
