"""Read back a selected Docling registration after the final KG rebuild.

Checks source/alias hashes, canonical reading-view pages, linked assets, immutable
parser derivatives, Figure image paths, chunks/FTS and retrieval. Text-presence
counts are diagnostic: legitimate blank pages and failed OCR must be classified
from the source, and no mathematical correctness or source-book completeness is
implied. This tool writes only the selected report, never KG stores.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'knowledge'))
sys.path.insert(0,str(Path(__file__).parent))
from docling_assets import local_asset_targets
from docling_register import file_sha256, resolve_input


def page_blocks(text):
    matches=list(re.finditer(r'<!-- PDF page (\d+) -->',text))
    return [(int(match[1]),text[match.end():matches[i+1].start() if i+1<len(matches) else len(text)])
            for i,match in enumerate(matches)]


def text_presence(text):
    lines=[line for line in text.splitlines()
           if not line.lstrip().startswith(('![','[Original page '))]
    visible=re.sub(r'<!--.*?-->',' ','\n'.join(lines),flags=re.S)
    letters=sum(char.isalpha() for char in visible)
    words=len(re.findall(r'[^\W\d_]{2,}',visible,re.UNICODE))
    return {'alphabetic_characters':letters,'word_tokens':words,
            'state':'TEXT_PRESENT' if letters>=80 else 'LOW_TEXT_REVIEW_REQUIRED'}


def verify_assets(text, base, *, root=ROOT):
    root=Path(root).resolve();base=Path(base)
    assets=[]
    for target in local_asset_targets(text):
        asset=(base/target).resolve()
        try:
            relative=asset.relative_to(root)
        except ValueError:
            raise ValueError('Generated asset escapes repository: '+str(asset)) from None
        if not asset.is_file():
            raise FileNotFoundError('Missing generated asset: '+str(asset))
        assets.append({'path':str(relative),'sha256':file_sha256(asset)})
    return assets


def _normalized_text(text):
    return ' '.join(unicodedata.normalize('NFKC',text).casefold().split())


def body_fts_probe(conn, document_id, page, term, *, require_page=True):
    query='text : "'+term.replace('"','""')+'"'
    hits=conn.execute('SELECT c.page_start,c.page_end FROM chunks_fts JOIN chunks c '
                      'ON c.chunk_id=chunks_fts.chunk_id WHERE chunks_fts MATCH ? AND c.doc_id=?',
                      (query,document_id)).fetchall()
    matching=[dict(hit) for hit in hits if not require_page or hit['page_start']<=page<=hit['page_end']]
    return {'term':term,'query':query,'source_pdf_page':page,'found':bool(matching),
            'page_anchored':require_page,'hit_pages':matching[:10]}


def _classifications(paths):
    results={}
    for path in paths:
        payload=json.loads(path.read_text())
        for row in payload.get('pages',[]):
            if not row.get('verified_original_page') or not row.get('basis'):
                raise ValueError('Page classification must identify source-page verification and basis')
            results[(row['source_sha256'],row['page'])]=row
    return results


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--report',type=Path,required=True)
    ap.add_argument('--input-map',type=Path)
    ap.add_argument('--expect-inputs',type=int)
    ap.add_argument('--expect-documents',type=int)
    ap.add_argument('--expect-pages',type=int)
    ap.add_argument('--page-classifications',type=Path,action='append',default=[])
    ap.add_argument('--source-quality-json',type=Path,action='append',default=[])
    ap.add_argument('--body-probes-json',type=Path,
                    help='Optional {probes:[{source_sha256,page,terms,minimum_terms}]} original-page body probes')
    ns=ap.parse_args(argv)
    from kg import api,store

    report=json.loads(ns.report.read_text())
    documents=report['document_reports']
    inputs=report.get('input_reports',[])
    expected_inputs=[resolve_input(row) for row in json.loads(ns.input_map.read_text())['documents']] if ns.input_map else inputs
    expected_set={(row['input_pdf'],row['source_pdf'],row['sha256']) for row in expected_inputs}
    registered_set={(row['input_pdf'],row['source_pdf'],row['sha256']) for row in inputs}
    if expected_set!=registered_set or len(expected_inputs)!=len(inputs):
        raise ValueError('Registered input aliases do not match the selected input inventory')
    for name,actual,expected in [('inputs',len(inputs),ns.expect_inputs),
                                 ('documents',len(documents),ns.expect_documents),
                                 ('pages',sum(row['page_count'] for row in documents),ns.expect_pages)]:
        if expected is not None and actual!=expected:
            raise ValueError(f'Expected {expected} {name}; observed {actual}')
    if len({row['source_sha256'] for row in documents})!=len(documents):
        raise ValueError('Report double-counts exact-copy payloads')
    graph=json.loads((ROOT/'knowledge/graph/graph.json').read_text())
    nodes={row['id']:row for row in graph['nodes']}
    page_reviews=_classifications(ns.page_classifications)
    required_probes=json.loads(ns.body_probes_json.read_text()).get('probes',[]) if ns.body_probes_json else []
    conn=store.connect()
    try:
        for row in documents:
            document=api.get_document(row['document_id'])
            if document['sha256']!=row['source_sha256']:
                raise ValueError('KG document source identity differs: '+row['document_id'])
            if file_sha256(ROOT/row['source_pdf'])!=row['source_sha256']:
                raise ValueError('Canonical PDF bytes differ: '+row['source_pdf'])
            if row['document_id'] not in nodes:
                raise ValueError('Document missing from assembled graph: '+row['document_id'])
            canonical=ROOT/row['generated_markdown'];text=canonical.read_text()
            if file_sha256(canonical)!=row['markdown_sha256']:
                raise ValueError('Canonical reading-view Markdown changed since registration')
            pages=page_blocks(text)
            if [page for page,_ in pages]!=list(range(1,row['page_count']+1)):
                raise ValueError('Missing/reordered original PDF page markers: '+str(canonical))
            row['asset_readback']=verify_assets(text,canonical.parent)
            row['local_asset_links']=len(row['asset_readback'])
            parser=ROOT/row['parser_artifacts'];raw_pages={};banked_assets=0
            for metadata in sorted(parser.glob('p*.meta.json')):
                batch=json.loads(metadata.read_text())
                if batch['source_sha256']!=row['source_sha256'] or file_sha256(ROOT/batch['raw_artifact'])!=batch['raw_sha256']:
                    raise ValueError('Raw Docling checkpoint identity differs: '+str(metadata))
                for page in batch['pages']:
                    file=ROOT/page['path']
                    if file_sha256(file)!=page['sha256']:
                        raise ValueError('Immutable parser-page Markdown changed: '+str(file))
                    verify_assets(file.read_text(),file.parent)
                    if not (ROOT/page['facsimile']).is_file():
                        raise FileNotFoundError('Original-page facsimile missing: '+page['facsimile'])
                    raw_pages[page['page']]=page
            if sorted(raw_pages)!=list(range(1,row['page_count']+1)):
                raise ValueError('Raw checkpoints do not cover every original PDF page')
            for metadata in sorted((parser/'kg').glob('*.meta.json')):
                bank=json.loads(metadata.read_text());markdown=ROOT/bank['markdown_artifact']
                if file_sha256(markdown)!=bank['markdown_sha256'] or file_sha256(ROOT/bank['raw_artifact'])!=bank['raw_sha256']:
                    raise ValueError('Immutable banked derivative differs: '+str(metadata))
                banked_assets+=len(verify_assets(markdown.read_text(),markdown.parent))
            row['banked_asset_links_verified']=banked_assets
            figures=[n for n in nodes.values() if n.get('type')=='Figure'
                     and n.get('document_id')==row['document_id'] and n.get('active',True)
                     and n.get('raw_artifact','').startswith(row['parser_artifacts']+'/kg/')]
            if len(figures)!=row['figure_crops']:
                raise ValueError('Current parser Figure count differs: '+row['document_id'])
            for figure in figures:
                image=list(local_asset_targets('![Figure](<'+str(figure.get('image_uri',''))+'>)'))
                if len(image)!=1 or not (ROOT/image[0]).is_file():
                    raise ValueError('Figure has no readable local image: '+figure['id'])
                if figure.get('source_sha256')!=row['source_sha256']:
                    raise ValueError('Figure source identity differs: '+figure['id'])
            row['graph_figures_verified']=len(figures)
            chunked_id=document.get('alternate_copy_of') or row['document_id']
            count=conn.execute('SELECT count(*) FROM chunks WHERE doc_id=?',(chunked_id,)).fetchone()[0]
            if count<=0:
                raise ValueError('No indexed chunks for canonical bibliographic copy: '+chunked_id)
            # Query the actual SQLite FTS table separately from metadata search.
            columns=conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            fts_table=next((v[0] for v in columns if v[0] in ('chunks_fts','chunk_fts')),None)
            if not fts_table:
                raise ValueError('FTS table is unavailable')
            fts_count=conn.execute(f'SELECT count(*) FROM {fts_table} WHERE doc_id=?',(chunked_id,)).fetchone()[0]
            if fts_count!=count:
                raise ValueError('FTS/chunk document counts differ: '+chunked_id)
            result=api.search_documents(document['title'] or document['filename'],limit=100)
            found=next((r for r in result['documents'] if r['doc']['id']==chunked_id),None)
            if found is None:
                raise ValueError('Document retrieval probe failed: '+row['document_id'])
            row.update(chunks=conn.execute('SELECT count(*) FROM chunks WHERE doc_id=?',(row['document_id'],)).fetchone()[0],
                       canonical_chunks=count,fts_chunks=fts_count,
                       retrieval_probe={'query':document['title'] or document['filename'],
                                        'canonical_chunked_document':chunked_id,'found':True,'pages':found['pages']})
            # A metadata/title hit cannot expose an OCR reading-view that lost
            # picture-child prose. Exercise actual indexed body text separately.
            metadata_terms=set(re.findall(r'[A-Za-z]+',document['title'].casefold()))
            stop={'original','facsimile','figure','copyright','reserved','rights','docling',
                  'formula','decoded','parser','http','https','source','markdown'}
            generic=[]
            for page,text_ in sorted(pages,key=lambda item:text_presence(item[1])['alphabetic_characters'],reverse=True):
                terms=list(dict.fromkeys(w.casefold() for w in re.findall(r'\b[A-Za-z]{6,20}\b',text_)
                                         if w.casefold() not in metadata_terms|stop))
                for term in terms[:30]:
                    probe=body_fts_probe(conn,chunked_id,page,term,require_page=chunked_id==row['document_id'])
                    if probe['found']:
                        generic.append(probe)
                        if len(generic)>=3:
                            break
                if generic:
                    break
            if not generic:
                raise ValueError('No body-text FTS probe succeeded: '+row['document_id'])
            required=[]
            page_texts=dict(pages)
            for specification in required_probes:
                if specification['source_sha256']!=row['source_sha256']:
                    continue
                page=specification['page'];normalized=_normalized_text(page_texts.get(page,''))
                term_results=[]
                for term in specification['terms']:
                    result=body_fts_probe(conn,chunked_id,page,term)
                    result['present_in_canonical_page']=_normalized_text(term) in normalized
                    term_results.append(result)
                passed=sum(r['found'] and r['present_in_canonical_page'] for r in term_results)
                minimum=specification.get('minimum_terms',len(term_results))
                if passed<minimum:
                    raise ValueError('Required original-page body probe failed: '+str(specification))
                required.append({'specification':specification,'term_results':term_results,'terms_verified':passed})
            row['body_text_retrieval_probes']={'generic':generic,'required_original_page':required,
                'scope':'Actual chunk text/FTS retrieval, distinct from title metadata search; no OCR semantic-correctness verdict.'}
            coverage=[]
            for page,text_ in pages:
                raw=raw_pages[page];presence=text_presence(text_)
                review=page_reviews.get((row['source_sha256'],page))
                coverage.append({'page':page,**presence,'raw_parser_text_presence':text_presence((ROOT/raw['path']).read_text()),
                                 'facsimile':raw['facsimile'],'original_page_classification':review})
            row['page_text_coverage']={'scope':'Canonical reading-view text presence compared with immutable parser text; low-text pages are not automatically extraction failures or legitimate blanks. Mathematical fidelity and printed-book completeness are unverified.',
                                     'pages':coverage,'low_text_pages':[p['page'] for p in coverage if p['state']!='TEXT_PRESENT'],
                                     'total_word_tokens':sum(p['word_tokens'] for p in coverage)}
            print(row['document_id'],row['page_count'],'pages',count,'canonical chunks',len(figures),'figures; readback OK',flush=True)
        for item in inputs:
            resolved=resolve_input(item)
            doc=api.get_document(item['document_id'])
            if resolved['sha256']!=doc['sha256'] or resolved['source_pdf'] not in [doc['source_pdf'],*doc.get('alternate_paths',[])]:
                raise ValueError('Input alias is absent from its KG document: '+resolved['source_pdf'])
    finally:
        conn.close()
    source_quality=[]
    missing_probe_sources={p['source_sha256'] for p in required_probes}-{row['source_sha256'] for row in documents}
    if missing_probe_sources:
        raise ValueError('Body probe refers to an unselected source: '+str(missing_probe_sources))
    for path in ns.source_quality_json:
        quality=json.loads(path.read_text())
        if quality.get('source_sha256') not in {row['source_sha256'] for row in documents}:
            raise ValueError('Source-quality observation is not bound to a selected payload')
        source_quality.append({'path':str(path),'sha256':file_sha256(path),'observation':quality})
    report.update(readback_state='SOURCE_ALIAS_HASHES_PDF_PAGES_ASSETS_GRAPH_FIGURES_IMMUTABLE_DERIVATIVES_FTS_RETRIEVAL_VERIFIED_TEXT_PRESENCE_REPORTED',
                  linked_asset_occurrences=sum(row['local_asset_links'] for row in documents),
                  unique_payloads_verified=len(documents),input_aliases_verified=len(inputs),
                  source_quality_observations=source_quality)
    temporary=ns.report.with_suffix(ns.report.suffix+'.readback.tmp')
    temporary.write_text(json.dumps(report,indent=1,ensure_ascii=False)+'\n');temporary.replace(ns.report)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
