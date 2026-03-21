import os
from django.core.management.base import BaseCommand
from django.contrib.auth.models import User
from django.conf import settings as django_settings

import chromadb
from chromadb.config import Settings as ChromaSettings


CANONICAL_DOCS = [
    "calculus_fundamentals.txt",
    "linear_algebra.txt",
    "number_theory.txt",
]


class Command(BaseCommand):
    help = "Delete stale embeddings and re-embed media docs using mistral-7b"

    def handle(self, *args, **kwargs):
        self.stdout.write("=" * 60)
        self.stdout.write("Rebuild Embeddings — mistral-7b")
        self.stdout.write("=" * 60)

        user = User.objects.first()
        if not user:
            self.stderr.write("❌ No user. Run createsuperuser first.")
            return

        # ── Step 1: Clear ChromaDB ──────────────────────────────
        self.stdout.write("\n[1/4] Clearing ChromaDB…")
        persist_dir = os.path.join(django_settings.BASE_DIR, "chroma_db")
        client = chromadb.PersistentClient(
            path=persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        try:
            client.delete_collection("document_chunks")
            self.stdout.write("  ✅ Deleted collection 'document_chunks'")
        except Exception:
            self.stdout.write("  ℹ️  Collection didn't exist yet")
        collection = client.get_or_create_collection("document_chunks")
        self.stdout.write(f"  ✅ Fresh collection created (count={collection.count()})")

        # ── Step 2: Clear Postgres ──────────────────────────────
        self.stdout.write("\n[2/4] Clearing Postgres Document records…")
        from documents.models import Document, DocumentChunk
        chunk_count = DocumentChunk.objects.count()
        doc_count   = Document.objects.count()
        DocumentChunk.objects.all().delete()
        Document.objects.all().delete()
        self.stdout.write(f"  ✅ Deleted {doc_count} documents, {chunk_count} chunks")

        # ── Step 3: Process each canonical doc ─────────────────
        self.stdout.write("\n[3/4] Processing canonical documents…")
        media_dir = os.path.join(django_settings.MEDIA_ROOT, "documents")

        from retrieval.document_processor import DocumentProcessor
        processor = DocumentProcessor()

        for fname in CANONICAL_DOCS:
            fpath = os.path.join(media_dir, fname)
            if not os.path.exists(fpath):
                self.stderr.write(f"  ⚠️  Not found: {fpath} — skipping")
                continue

            title = fname.replace("_", " ").replace(".txt", "").title()
            size  = os.path.getsize(fpath)

            # Create Document record
            doc = Document.objects.create(
                user=user,
                title=title,
                file=os.path.relpath(fpath, django_settings.MEDIA_ROOT),
                file_type="txt",
                file_size=size,
                processed=False,
            )

            self.stdout.write(f"\n  📄 Processing '{title}' ({size} bytes)…")
            try:
                result = processor.process_document(doc.id)
                doc.refresh_from_db()
                self.stdout.write(f"  ✅ '{title}' → {doc.chunk_count} chunks embedded")
            except Exception as e:
                self.stderr.write(f"  ❌ Error processing '{title}': {e}")
                import traceback
                self.stderr.write(traceback.format_exc())

        # ── Step 4: Verify ──────────────────────────────────────
        self.stdout.write("\n[4/4] Verification…")
        total_docs   = Document.objects.filter(user=user, processed=True).count()
        total_chunks = collection.count()

        self.stdout.write("=" * 60)
        self.stdout.write(f"✅ Done!")
        self.stdout.write(f"   Postgres: {total_docs} processed documents")
        self.stdout.write(f"   ChromaDB: {total_chunks} chunk embeddings")
        self.stdout.write("=" * 60)
