"""
Modular core subsystems for the Handwriting Automator rendering pipeline:
- engine.image_io          : Unicode-safe & EXIF-aware image loading, pen colors & glyph ink sanitization
- engine.doc_parser        : Structured DOCX, PDF, Markdown & text document parsing
- engine.template_analyzer : Ruled line curve tracking, red/spiral margin detection & custom margin overrides
- engine.page_effects      : Physical Multiply ink blending, freehand underlines, dates, page numbers & optics
"""
