"""Export all OCR text, including picture children, without changing raw checkpoints.

Preserves original canonical Markdown and every parser batch/page checksum.
The reading view stays unreviewed; chart labels may appear alongside prose.
"""
from __future__ import annotations
import argparse,hashlib,importlib.metadata,json,os,re,sys
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).parent))
from sync_corpus import load_manifest,_write_manifest


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--input-map',type=Path,required=True);ap.add_argument('--allow-incomplete',action='store_true');args=ap.parse_args()
    from docling_core.types.doc import DoclingDocument,ImageRefMode
    selected={r['sha256'] for r in json.loads(args.input_map.read_text())['documents']};rows=load_manifest();by_sha={}
    for row in rows:
        if row['sha256'] in selected and row.get('converter')=='docling' and row.get('docling_artifacts'):by_sha.setdefault(row['sha256'],row)
    if not args.allow_incomplete and selected-set(by_sha):raise RuntimeError('Selected conversions are incomplete')
    for row in by_sha.values():
        dest=ROOT/row['docling_artifacts'];version=importlib.metadata.version('docling-core');view=dest/'reading_views'/('traverse-pictures-v1-'+version);view.mkdir(parents=True,exist_ok=True)
        out=ROOT/'propulsion_texts/propulsion_texts_for_agents'/row['output_markdown'];previous=out.read_bytes();prior=view/('prior-canonical-'+hashlib.sha256(previous).hexdigest()+'.md')
        if not prior.exists():prior.write_bytes(previous)
        pages=[];body=[]
        for metadata in sorted(dest.glob('p*.meta.json')):
            batch=json.loads(metadata.read_text());document=DoclingDocument.load_from_json(ROOT/batch['raw_artifact'])
            for item in batch['pages']:
                page=item['page'];text=document.export_to_markdown(page_no=page,traverse_pictures=True,image_mode=ImageRefMode.REFERENCED)
                facsimile=ROOT/item['facsimile'];relative=Path(os.path.relpath(facsimile,view)).as_posix();text+='\n\n[Original page '+str(page)+' facsimile]('+relative+')\n'
                # All local picture URIs in raw JSON point to retained crops.
                text=re.sub(r'(?<=\()'+re.escape(str(dest))+r'/',Path(os.path.relpath(dest,view)).as_posix()+'/',text)
                path=view/f'page-{page:04}.md'
                if path.exists() and path.read_text()!=text:raise RuntimeError('Immutable reading view differs: '+str(path))
                if not path.exists():path.write_text(text)
                pages.append({'page':page,'path':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
                def canonical_link(match):
                    target=match[2]
                    if target.startswith(('http:','https:','#','mailto:')):return match[0]
                    try:exists=(view/target).is_file()
                    except OSError:exists=False
                    return match[1]+Path(os.path.relpath((view/target).resolve(),out.parent)).as_posix()+match[3] if exists else match[0]
                canonical_text=re.sub(r'(!?\[[^\]]*\]\()([^\n)]+)(\))',canonical_link,text)
                body.append('<!-- PDF page '+str(page)+' -->\n\n'+canonical_text)
        if [p['page'] for p in pages]!=list(range(1,row['page_count']+1)):raise RuntimeError('Reading view omitted pages')
        header=previous.decode().split('<!-- PDF page ',1)[0]
        if 'Reading view includes OCR text' not in header:header+='> Reading view includes OCR text nested inside picture regions; chart labels and parser reading-order errors remain unreviewed.\n\n'
        out.write_text(header+'\n\n'.join(body))
        row.update(docling_reading_view=str(view.relative_to(ROOT)),markdown_chars=len(out.read_text()))
        (view/'view.json').write_text(json.dumps({'version':'traverse-pictures-v1','docling_core_version':version,'traverse_pictures':True,'source_sha256':row['sha256'],'pages':pages,'scope':'Unreviewed reading-view export; raw parser artifacts and prior canonical Markdown retained.'},indent=1)+'\n')
        print(json.dumps({'state':'READING_VIEW_EXPORTED','pdf':row['source_pdf'],'pages':len(pages),'artifacts':str(view.relative_to(ROOT))}),flush=True)
    for row in rows:
        if row['sha256'] in by_sha:row.update(docling_reading_view=by_sha[row['sha256']]['docling_reading_view'])
    _write_manifest(rows)

if __name__=='__main__':main()
