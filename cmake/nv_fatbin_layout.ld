/* Section placement for the collected device image.
 *
 * Every device translation unit contributes an allocated, read-only
 * .nv_fatbin section.  The default script keeps allocated read-only input
 * in the segment between executable .text and the writable .got/.tbss
 * segment.  Once the collected image is large enough, that segment pushes
 * .got and .tbss more than 2^31 bytes away from .text, and the host code's
 * 32-bit PC-relative, GOT and TLS relocations no longer fit.
 *
 * Host code reaches the image only through the 64-bit pointer held in the
 * small writable .nvFatBinSegment object, so no 32-bit displacement into
 * the image is required.  Placing .nv_fatbin at the end of the image keeps
 * .text, .got and .tbss adjacent while leaving the image where the runtime
 * can still find it.
 */
SECTIONS
{
  .nv_fatbin : { *(.nv_fatbin) }
}
INSERT AFTER .bss;
