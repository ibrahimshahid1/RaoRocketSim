"""Register checkpointed Docling imports in the existing KG, preserving parser scope.

Run after docling_import.py. Does not infer verified claims or change model support.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'knowledge'))
sys.path.insert(0,str(Path(__file__).parent))
from kg.ingest import build_manifest
from kg.enrichment import integrate
from docling_enrich import publish_attempt, model_revisions
from sync_corpus import load_manifest, _write_manifest
from docling_assets import local_asset_targets, rewrite_local_asset_targets


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def resolve_input(entry, *, root=ROOT):
    """Bind an external input alias to an existing, byte-verified corpus PDF.

    Identity inventories name Downloads paths; copy inventories name corpus paths.
    Neither filename similarity nor the canonical payload row alone proves that a
    particular input alias was copied. Check the requested alias's actual bytes.
    """
    root = Path(root).resolve()
    corpus = (root / 'propulsion_texts').resolve()
    expected = entry.get('sha256', '')
    if not re.fullmatch('[0-9a-fA-F]{64}', expected):
        raise ValueError('Input inventory requires a SHA-256: ' + str(entry))
    expected = expected.lower()
    supplied = entry.get('input_pdf') or entry.get('source_pdf')
    if not supplied:
        raise ValueError('Input inventory requires input_pdf or source_pdf')
    source_value = entry.get('source_pdf', supplied)

    def inside(value):
        p = Path(value)
        if not p.is_absolute():
            p = root / p if p.parts and p.parts[0] == 'propulsion_texts' else corpus / p
        p = p.resolve()
        try:
            p.relative_to(corpus)
        except ValueError:
            return None
        return p

    explicit = entry.get('corpus_pdf') or entry.get('corpus_path')
    if explicit:
        candidate = inside(explicit)
        if candidate is None:
            raise ValueError('Explicit corpus path escapes propulsion_texts: ' + str(explicit))
    else:
        candidate = inside(source_value)
        if candidate is None:
            # External inventories retain the source filename after the copy.
            candidate = inside(entry.get('filename') or Path(supplied).name)
    if candidate is None or not candidate.is_file():
        raise FileNotFoundError('Copied corpus alias is missing: ' + str(candidate))
    if file_sha256(candidate) != expected:
        raise ValueError('Copied corpus alias SHA-256 differs: ' + str(candidate))
    original = Path(supplied)
    if not original.is_absolute():
        original = inside(supplied)
    if original is None or not original.is_file():
        raise FileNotFoundError('Original input PDF is missing: ' + str(supplied))
    if file_sha256(original) != expected:
        raise ValueError('Original input PDF SHA-256 differs: ' + str(original))
    return {**entry, 'input_pdf': str(original), 'source_pdf': str(candidate.relative_to(root)),
            'inventory_source_pdf': source_value, 'sha256': expected}


def normalized_identifier(info):
    """Prefer a raw DOI; preserve explicit blank DOI/version distinctions."""
    original = info.get('source_identifier', info.get('doi', '')) or ''
    doi = info.get('doi')
    if doi is None and str(original).lower().startswith('doi:'):
        doi = str(original)[4:]
    doi = re.sub(r'^(?:doi:\s*|https?://(?:dx\.)?doi\.org/)', '', str(doi or '').strip(), flags=re.I)
    if doi:
        if not re.fullmatch(r'10\.\d{4,9}/\S+', doi):
            raise ValueError('Malformed DOI in bibliography inventory: ' + doi)
        return doi, 'DOI', original
    # Deliberately blank DOI must not be filled with a related journal version.
    if str(original).lower().startswith(('doi:', 'http://doi.org/', 'https://doi.org/')):
        return '', 'UNRESOLVED', original
    kind = str(original).split(':', 1)[0] if ':' in str(original) else 'UNRESOLVED'
    return str(original), kind, original


def synchronize_aliases(rows, inputs, primary_by_sha, *, root=ROOT):
    """All exact-copy aliases use the selected derivative, retaining prior rows."""
    by_path = {r.get('source_pdf'): r for r in rows}
    aliases = list(inputs)
    requested = {entry['source_pdf'] for entry in inputs}
    for row in rows:
        path = str(Path('propulsion_texts') / row['source_pdf'])
        if row.get('sha256') in primary_by_sha and path not in requested:
            pdf = Path(root) / path
            if not pdf.is_file() or file_sha256(pdf) != row['sha256']:
                raise ValueError('Existing exact-copy alias has unavailable/different bytes: ' + path)
            aliases.append({'source_pdf': path, 'sha256': row['sha256']})
    for entry in aliases:
        relative = str(Path(entry['source_pdf']).relative_to('propulsion_texts'))
        prior = by_path.get(relative)
        if prior and prior.get('sha256') != entry['sha256']:
            raise ValueError('Manifest alias identity differs from copied PDF: ' + relative)
        primary = primary_by_sha[entry['sha256']]
        desired = {**copy.deepcopy(primary), 'source_pdf': relative,
                   'source_container': Path(relative).name}
        if relative != primary['source_pdf']:
            desired['duplicate_of'] = primary['source_pdf']
        if prior and prior != desired and prior is not primary:
            history = Path(root) / primary['docling_artifacts'] / 'alias_history'
            history.mkdir(parents=True, exist_ok=True)
            payload = (json.dumps(prior, indent=1, ensure_ascii=False) + '\n').encode()
            retained = history / (hashlib.sha256(payload).hexdigest() + '.json')
            if retained.exists() and retained.read_bytes() != payload:
                raise ValueError('Alias-history identity collision')
            if not retained.exists():
                retained.write_bytes(payload)
        if prior is not None:
            prior.clear()
            prior.update(desired)
        else:
            rows.append(desired)
            by_path[relative] = desired
    return rows


def relocate_assets(text, source_base, target_base, *, root=ROOT):
    source_base, target_base, root = map(lambda p: Path(p).resolve(), (source_base, target_base, root))
    def rewrite(target):
        asset = (source_base / target).resolve()
        try:
            asset.relative_to(root)
        except ValueError:
            raise ValueError('Generated asset escapes repository: ' + str(asset)) from None
        if not asset.is_file():
            raise FileNotFoundError('Missing generated asset: ' + str(asset))
        return Path(os.path.relpath(asset, target_base)).as_posix()
    return rewrite_local_asset_targets(text, rewrite)


def banked_batch_markdown(batch, bank, *, root=ROOT):
    """Bank the immutable parser pages, never substitute the reading-view text."""
    root = Path(root)
    pieces = []
    for record in batch['pages']:
        page_path = root / record['path']
        if file_sha256(page_path) != record['sha256']:
            raise ValueError('Immutable parser-page Markdown differs: ' + record['path'])
        pieces.append(f'<!-- PDF page {record["page"]} -->\n' +
                      relocate_assets(page_path.read_text(),page_path.parent,bank,root=root))
    return '\n\n'.join(pieces)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bibliography-json',type=Path)
    ap.add_argument('--conversion-log',type=Path)
    ap.add_argument('--input-map',type=Path,help='Select source hashes and preserve exact-copy input aliases from a documents[] inventory')
    ap.add_argument('--report-path',type=Path,default=Path('knowledge/reports/docling_import_'+datetime.now(timezone.utc).date().isoformat()+'.json'))
    ap.add_argument('--run-id',default=datetime.now(timezone.utc).date().isoformat())
    args=ap.parse_args()
    report_path=args.report_path if args.report_path.is_absolute() else ROOT/args.report_path
    if report_path.exists():
        previous_report=json.loads(report_path.read_text())
        if previous_report.get('run_id') != args.run_id:
            ap.error('Refusing to replace a report from a different/legacy run: '+str(report_path))
    os.environ.setdefault('HF_HOME',str(ROOT/'knowledge/.work/huggingface'))
    agents=ROOT/'propulsion_texts/propulsion_texts_for_agents'
    rows=load_manifest()
    bibliography=json.loads(args.bibliography_json.read_text())['documents'] if args.bibliography_json else []
    bib={r['sha256']:r for r in bibliography}
    inputs=[resolve_input(entry) for entry in json.loads(args.input_map.read_text())['documents']] if args.input_map else []
    selected={r['sha256'] for r in inputs} if inputs else None
    warnings=set()
    if args.conversion_log:
        log=args.conversion_log.read_text(errors='replace')
        warnings={Path(p).name for p in re.findall(r'OSD failed \(doc (.*?), page:',log)}
        retained_log=agents/'docling_import'/('conversion-'+args.run_id+'.log')
        retained_log.write_text(log)
    imported=[]
    by_sha={}
    for r in rows:
        if r.get('converter')=='docling' and r.get('docling_artifacts') and (selected is None or r['sha256'] in selected):
            by_sha.setdefault(r['sha256'],r)
    if selected and selected-set(by_sha): raise RuntimeError('Some selected payloads have no completed Docling conversion: '+str(selected-set(by_sha)))
    imported=list(by_sha.values())
    index_path=agents/'paper_index.json'
    paper_index=json.loads(index_path.read_text())
    index_md=agents/'paper_index.md'
    index_lines=[]
    for r in imported:
        info=bib.get(r['sha256'],{})
        if info:
            identifier, kind, original_identifier = normalized_identifier(info)
            r.update(pdf_title=info['title'],pdf_author=', '.join(info['authors']),source_identifier=identifier,
                     source_identifier_kind=kind,source_identifier_original=original_identifier)
            r['bibliographic_basis']=info.get('metadata_basis','Original-PDF identity inventory supplied during registration; not a transcription-quality verdict.')
            for note in [*info.get('limitations',[]),info.get('identity_note','')]:
                if note and note not in r['issues']:r['issues'].append(note)
        if r['source_pdf'] in warnings:
            note='Tesseract orientation detection warned on sparse OCR crops; Docling returned success on all requested pages. Equations and OCR still require page comparison. See '+str(retained_log.relative_to(agents))+'.'
            if note not in r['issues']: r['issues'].append(note)
        if info and not any(x.get('PDF path')==r['source_pdf'] for x in paper_index):
            pid='PAPER-DOCLING-'+r['sha256'][:12].upper()
            paper_index.append({'Paper ID':pid,'Title':info['title'],'Authors':', '.join(info['authors']),
                'Year':info['year'],'DOI or report number':identifier,
                'PDF path':r['source_pdf'],'Markdown path':r['output_markdown'],
                'Topics':['CFD','Nozzle design','Propulsion'],'Keywords':[],
                'Extraction status':r['extraction_status'],
                'Source identifier kind':kind,'Source identifier original':original_identifier,
                'Metadata basis':info.get('metadata_basis','Original PDF identity inventory')})
            index_lines.append(f'| {pid} | {info["title"]} | {", ".join(info["authors"])} | {info["year"]} | CFD, Nozzle design, Propulsion | [{r["source_pdf"]}](<../{r["source_pdf"]}>) | [{r["output_markdown"]}](<{r["output_markdown"]}>) | needs_review |')
        # Canonical Markdown uses portable paths; preserve checkpoint/raw artifacts.
        out=agents/r['output_markdown']
        dest=ROOT/r['docling_artifacts']
        text=relocate_assets(out.read_text(),out.parent,out.parent)
        out.write_text(text)
        r['markdown_chars']=len(text)
        for target in local_asset_targets(text):
            if not (out.parent/target).is_file(): raise RuntimeError('Broken Markdown asset: '+target)
        markers=list(map(int,re.findall(r'<!-- PDF page (\d+) -->',text)))
        if markers!=list(range(1,r['page_count']+1)): raise RuntimeError('Incorrect page markers: '+str(out))
    # Exact-copy aliases share one bibliography and derivative, independently
    # of which filename is shortest and therefore chosen as canonical by ingest.
    synchronize_aliases(rows,inputs,by_sha)
    # Refresh pre-existing index rows too: a prefixed DOI or old parser route
    # must not outrank the newly selected verified metadata in build_manifest.
    for r in rows:
        if r.get('sha256') not in by_sha:
            continue
        for indexed in paper_index:
            if indexed.get('PDF path') == r['source_pdf']:
                indexed.update(Title=r.get('pdf_title',''),Authors=r.get('pdf_author',''),
                               **{'DOI or report number':r.get('source_identifier',''),
                                  'Markdown path':r['output_markdown'],
                                  'Extraction status':r['extraction_status'],
                                  'Source identifier kind':r.get('source_identifier_kind','UNRESOLVED'),
                                  'Source identifier original':r.get('source_identifier_original','')})
                if r['sha256'] in bib:
                    indexed['Year']=bib[r['sha256']].get('year')
    _write_manifest(rows)
    index_path.write_text(json.dumps(paper_index,indent=1,ensure_ascii=False)+'\n')
    if index_lines:
        with index_md.open('a') as stream: stream.write('\n'+'\n'.join(index_lines)+'\n')
    documents={d['sha256']:d for d in build_manifest()}
    reports=[]
    document_reports=[]
    for row in imported:
        d=documents[row['sha256']]
        dest=ROOT/row['docling_artifacts']
        for path in sorted(dest.glob('p*.meta.json')):
            batch=json.loads(path.read_text())
            raw=ROOT/batch['raw_artifact']
            if batch['source_sha256'] != row['sha256'] or file_sha256(raw) != batch['raw_sha256']:
                raise ValueError('Checkpoint source/raw identity differs: '+str(path))
            metadata={k:batch[k] for k in ('source_pdf','source_sha256','page_range','options','versions','conversion_status','elapsed_seconds')}
            metadata.update(document_id=d['id'],model_revisions=model_revisions(),
                            model_revision_scope='Observed cached refs, not runtime attestation.',
                            observed_pages=list(range(batch['page_range'][0],batch['page_range'][1]+1)),
                            attempt_id='bulk-'+hashlib.sha256(path.read_bytes()).hexdigest(),
                            attempt_created_at=batch['converted_at'])
            bank=dest/'kg'
            bank.mkdir(exist_ok=True)
            md=banked_batch_markdown(batch,bank)
            for target in local_asset_targets(md):
                if not (bank/target).is_file(): raise RuntimeError('Broken banked Markdown asset: '+target)
            raw_pub,meta_pub=publish_attempt(raw.read_bytes(),md.encode(),metadata,dest=bank,root=ROOT)
            reports.append(integrate(raw_pub,meta_pub))
        document_reports.append({'document_id':d['id'],'source_pdf':d['source_pdf'],
            'source_sha256':d['sha256'],'page_count':d['page_count'],
            'generated_markdown':d['generated_markdown'],
            'markdown_sha256':hashlib.sha256((ROOT/d['generated_markdown']).read_bytes()).hexdigest(),
            'figure_crops':row['docling_picture_count'],'tables':row['docling_table_count'],
            'page_markers_verified':True,'all_local_markdown_links_verified':True,
            'conversion_issues':row['issues'],'parser_artifacts':row['docling_artifacts']})
        document_reports[-1].update(
            image_regions=row['docling_picture_count'],
            image_region_scope='Docling-detected image regions/crops, not a verified count of individual diagrams. Scanned page bodies may be classified as picture regions; reading-view picture-child traversal recovers their OCR. Original page facsimiles remain available and segmentation is unreviewed.',
            source_identifier=row.get('source_identifier',''),
            source_identifier_kind=row.get('source_identifier_kind','UNRESOLVED'),
            source_identifier_original=row.get('source_identifier_original',''),
            reading_view=row.get('docling_reading_view'),
            indexed_markdown_scope=('Reading-view canonical Markdown; raw checkpoint Markdown and immutable banked derivatives retained separately.'
                                    if row.get('docling_reading_view') else 'Canonical parser Markdown; immutable banked batch derivatives retained separately.'))
        print(json.dumps({'document_id':d['id'],'pages':d['page_count'],'figure_crops':row['docling_picture_count'],'state':'REGISTERED_DOC_AND_CANDIDATES'}),flush=True)
    input_reports=[{**entry,'document_id':documents[entry['sha256']]['id'],
                   'canonical_source_pdf':documents[entry['sha256']]['source_pdf'],
                   'generated_markdown':documents[entry['sha256']]['generated_markdown']} for entry in inputs]
    report={'run_id':args.run_id,'inputs':len(inputs) if inputs else len(imported),'documents':len(imported),'pages':sum(r['page_count'] for r in imported),'figures':sum(r['docling_picture_count'] for r in imported),'image_regions':sum(r['docling_picture_count'] for r in imported),'image_region_scope':'Legacy figures/figure_crops keys count Docling-detected image regions, which may include misclassified scanned page bodies; they are not verified individual diagrams.','input_reports':input_reports,'document_reports':document_reports,'batches':reports,'scope':'Full-page local Docling layout/OCR/table import of the supplied PDF payloads; unreviewed parser formulas and image segmentation; linked detected image crops and every original page facsimile; no scientific support promotion or complete printed-edition claim.'}
    report_path.parent.mkdir(parents=True,exist_ok=True)
    report_path.write_text(json.dumps(report,indent=1)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('batches','document_reports')}))

if __name__=='__main__': main()
