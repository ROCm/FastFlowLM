	.text
	.section	.text.fv_tile,"ax",@progbits
	.globl	fv_tile
	.p2align	5
	.type	fv_tile,@function
fv_tile:
	mov	r26, r8
	mov	r27, r9
	mov	r28, r10
	mov	r29, r11
	movx	r8, #0x309
	movx	r9, #0x1
	movx	r10, #0x1a
	movx	r11, #0x1b
	movx	r22, #0x2
	movx	r24, #0x0
	mov	p5, p1
	movxm	m2, #64
	mov	p4, p2
	nop
	padda	[p4], #0x100
	padda	[p4], #0x100
	nop
	nop
	.p2align	5
.Lfv_body:
	mova	r25, #0x0
	vlda.fill	[p1, lf1, r25] ; movx	i0, #0
	movx	i1, #1
	vldb.fill	[p0, lf0, r24] ; movx	i2, #2
	vldb.pop	mxi_za[i0], [p0, lf0, r24] ; movx	i3, #3
	vldb.pop	mxi_za[i1], [p0, lf0, r24] ; movx	i0, #4
	vlda	x12, [p2, #0x0] ; vldb.pop	mxi_za[i2], [p0, lf0, r24] ; movx	i1, #5
	vlda	x13, [p2, #0x80] ; vldb.pop	mxi_za[i3], [p0, lf0, r24] ; movx	i2, #6
	vlda	x14, [p2, #0x100] ; vldb.pop	mxi_za[i0], [p0, lf0, r24] ; movx	i3, #7
	vlda	x15, [p2, #0x180] ; vldb.pop	mxi_za[i1], [p0, lf0, r24] ; movx	i0, #8
	vldb.pop	mxi_za[i2], [p0, lf0, r24] ; movx	i1, #9
	vldb.pop	mxi_za[i3], [p0, lf0, r24] ; movx	i2, #10
	vldb.pop	mxi_za[i0], [p0, lf0, r24] ; movx	i3, #11
	vldb.pop	mxi_za[i1], [p0, lf0, r24] ; movx	i0, #12
	vldb.pop	mxi_za[i2], [p0, lf0, r24] ; movx	i1, #13
	vldb.pop	mxi_za[i3], [p0, lf0, r24] ; movx	i2, #14
	vldb.pop	mxi_za[i0], [p0, lf0, r24] ; movx	i3, #15
	vldb.pop	mxi_za[i1], [p0, lf0, r24] ; movx	i0, #16
	vldb.pop	mxi_za[i2], [p0, lf0, r24] ; movx	i1, #17
	vldb.pop	mxi_za[i3], [p0, lf0, r24] ; movx	i2, #18
	vldb.pop	mxi_za[i0], [p0, lf0, r24] ; movx	i3, #19
	vldb.pop	mxi_za[i1], [p0, lf0, r24] ; movx	i0, #20
	vldb.pop	mxi_za[i2], [p0, lf0, r24] ; movx	i1, #21
	vldb.pop	mxi_za[i3], [p0, lf0, r24] ; movx	i2, #22
	vldb.pop	mxi_za[i0], [p0, lf0, r24] ; movx	i3, #23
	vldb.pop	mxi_za[i1], [p0, lf0, r24] ; movx	i0, #24
	vldb.pop	mxi_za[i2], [p0, lf0, r24] ; movx	i1, #25
	vldb.pop	mxi_za[i3], [p0, lf0, r24] ; movx	i2, #26
	vldb.pop	mxi_za[i0], [p0, lf0, r24] ; movx	i3, #27
	vldb.pop	mxi_za[i1], [p0, lf0, r24] ; movx	i0, #28
	vldb.pop	mxi_za[i2], [p0, lf0, r24] ; movx	i1, #29
	vldb.pop	mxi_za[i3], [p0, lf0, r24] ; movx	i2, #30
	vldb.pop	mxi_za[i0], [p0, lf0, r24] ; movx	i3, #31
	vldb.pop	mxi_za[i1], [p0, lf0, r24]
	vldb.pop	mxi_za[i2], [p0, lf0, r24]
	vldb.pop	mxi_za[i3], [p0, lf0, r24]
	nop
	nop
	nop
	nop
	nop
	vmov	mxi_zb, mxi_za
	vlda.pop	mxi_y0, [p1, lf1, r25] ; movx	crintmmode, #0x2
	nop
	nop
	nop
	nop
	nop
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dma16, dma16, mxi_x0, mxi_zb, r8
	nop
	nop
	mmac.f	dma17, dma17, mxi_x1, mxi_zb, r8
	vconv.bf16.fp32	y2, dma16
	nop
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dma18, dma18, mxi_x2, mxi_zb, r8
	vconv.bf16.fp32	y3, dma17 ; movx	i0, #0
	vshuffle	x8, x4, x5, r10
	mmac.f	dma19, dma19, mxi_x3, mxi_zb, r8 ; vshuffle	x9, x4, x5, r11
	vconv.bf16.fp32	y2, dma18 ; vmov	za[i0], y4 ; movx	i1, #1
	vshuffle	x10, x6, x7, r10
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dma16, dma16, mxi_x0, mxi_zb, r8 ; vshuffle	x11, x6, x7, r11
	vconv.bf16.fp32	y3, dma19 ; vmov	za[i1], y5 ; movx	i2, #2
	vshuffle	x8, x4, x5, r10
	mmac.f	dma17, dma17, mxi_x1, mxi_zb, r8 ; vshuffle	x9, x4, x5, r11
	vconv.bf16.fp32	y2, dma16 ; vmov	za[i2], y4 ; movx	i3, #3
	vshuffle	x10, x6, x7, r10
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dma18, dma18, mxi_x2, mxi_zb, r8 ; vshuffle	x11, x6, x7, r11
	vconv.bf16.fp32	y3, dma17 ; vmov	za[i3], y5 ; movx	i0, #4
	vshuffle	x8, x4, x5, r10
	mmac.f	dma19, dma19, mxi_x3, mxi_zb, r8 ; vshuffle	x9, x4, x5, r11
	vconv.bf16.fp32	y2, dma18 ; vmov	za[i0], y4 ; movx	i1, #5
	vshuffle	x10, x6, x7, r10
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dma16, dma16, mxi_x0, mxi_zb, r8 ; vshuffle	x11, x6, x7, r11
	vconv.bf16.fp32	y3, dma19 ; vmov	za[i1], y5 ; movx	i2, #6
	vshuffle	x8, x4, x5, r10
	mmac.f	dma17, dma17, mxi_x1, mxi_zb, r8 ; vshuffle	x9, x4, x5, r11
	vconv.bf16.fp32	y2, dma16 ; vmov	za[i2], y4 ; movx	i3, #7
	vshuffle	x10, x6, x7, r10
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dma18, dma18, mxi_x2, mxi_zb, r8 ; vshuffle	x11, x6, x7, r11
	vconv.bf16.fp32	y3, dma17 ; vmov	za[i3], y5 ; movx	i0, #8
	vshuffle	x8, x4, x5, r10
	mmac.f	dma19, dma19, mxi_x3, mxi_zb, r8 ; vshuffle	x9, x4, x5, r11
	vconv.bf16.fp32	y2, dma18 ; vmov	za[i0], y4 ; movx	i1, #9
	vshuffle	x10, x6, x7, r10
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dma16, dma16, mxi_x0, mxi_zb, r8 ; vshuffle	x11, x6, x7, r11
	vconv.bf16.fp32	y3, dma19 ; vmov	za[i1], y5 ; movx	i2, #10
	vshuffle	x8, x4, x5, r10
	mmac.f	dma17, dma17, mxi_x1, mxi_zb, r8 ; vshuffle	x9, x4, x5, r11
	vconv.bf16.fp32	y2, dma16 ; vmov	za[i2], y4 ; movx	i3, #11
	vshuffle	x10, x6, x7, r10
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dma18, dma18, mxi_x2, mxi_zb, r8 ; vshuffle	x11, x6, x7, r11
	vconv.bf16.fp32	y3, dma17 ; vmov	za[i3], y5 ; movx	i0, #12
	vshuffle	x8, x4, x5, r10
	mmac.f	dma19, dma19, mxi_x3, mxi_zb, r8 ; vshuffle	x9, x4, x5, r11
	vconv.bf16.fp32	y2, dma18 ; vmov	za[i0], y4 ; movx	i1, #13
	vshuffle	x10, x6, x7, r10
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dma16, dma16, mxi_x0, mxi_zb, r8 ; vshuffle	x11, x6, x7, r11
	vconv.bf16.fp32	y3, dma19 ; vmov	za[i1], y5 ; movx	i2, #14
	vshuffle	x8, x4, x5, r10
	mmac.f	dma17, dma17, mxi_x1, mxi_zb, r8 ; vshuffle	x9, x4, x5, r11
	vconv.bf16.fp32	y2, dma16 ; vmov	za[i2], y4 ; movx	i3, #15
	vshuffle	x10, x6, x7, r10
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dma18, dma18, mxi_x2, mxi_zb, r8 ; vshuffle	x11, x6, x7, r11
	vconv.bf16.fp32	y3, dma17 ; vmov	za[i3], y5 ; movx	i0, #16
	vshuffle	x8, x4, x5, r10
	mmac.f	dma19, dma19, mxi_x3, mxi_zb, r8 ; vshuffle	x9, x4, x5, r11
	vconv.bf16.fp32	y2, dma18 ; vmov	za[i0], y4 ; movx	i1, #17
	vshuffle	x10, x6, x7, r10
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dma16, dma16, mxi_x0, mxi_zb, r8 ; vshuffle	x11, x6, x7, r11
	vconv.bf16.fp32	y3, dma19 ; vmov	za[i1], y5 ; movx	i2, #18
	vshuffle	x8, x4, x5, r10
	mmac.f	dma17, dma17, mxi_x1, mxi_zb, r8 ; vshuffle	x9, x4, x5, r11
	vconv.bf16.fp32	y2, dma16 ; vmov	za[i2], y4 ; movx	i3, #19
	vshuffle	x10, x6, x7, r10
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dma18, dma18, mxi_x2, mxi_zb, r8 ; vshuffle	x11, x6, x7, r11
	vconv.bf16.fp32	y3, dma17 ; vmov	za[i3], y5 ; movx	i0, #20
	vshuffle	x8, x4, x5, r10
	mmac.f	dma19, dma19, mxi_x3, mxi_zb, r8 ; vshuffle	x9, x4, x5, r11
	vconv.bf16.fp32	y2, dma18 ; vmov	za[i0], y4 ; movx	i1, #21
	vshuffle	x10, x6, x7, r10
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dma16, dma16, mxi_x0, mxi_zb, r8 ; vshuffle	x11, x6, x7, r11
	vconv.bf16.fp32	y3, dma19 ; vmov	za[i1], y5 ; movx	i2, #22
	vshuffle	x8, x4, x5, r10
	mmac.f	dma17, dma17, mxi_x1, mxi_zb, r8 ; vshuffle	x9, x4, x5, r11
	vconv.bf16.fp32	y2, dma16 ; vmov	za[i2], y4 ; movx	i3, #23
	vshuffle	x10, x6, x7, r10
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dma18, dma18, mxi_x2, mxi_zb, r8 ; vshuffle	x11, x6, x7, r11
	vconv.bf16.fp32	y3, dma17 ; vmov	za[i3], y5 ; movx	i0, #24
	vshuffle	x8, x4, x5, r10
	mmac.f	dma19, dma19, mxi_x3, mxi_zb, r8 ; vshuffle	x9, x4, x5, r11
	vconv.bf16.fp32	y2, dma18 ; vmov	za[i0], y4 ; movx	i1, #25
	vshuffle	x10, x6, x7, r10
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dma16, dma16, mxi_x0, mxi_zb, r8 ; vshuffle	x11, x6, x7, r11
	vconv.bf16.fp32	y3, dma19 ; vmov	za[i1], y5 ; movx	i2, #26
	vshuffle	x8, x4, x5, r10
	mmac.f	dma17, dma17, mxi_x1, mxi_zb, r8 ; vshuffle	x9, x4, x5, r11
	vconv.bf16.fp32	y2, dma16 ; vmov	za[i2], y4 ; movx	i3, #27
	movs	p1, p5 ; vshuffle	x10, x6, x7, r10
	mmac.f	dma18, dma18, mxi_x2, mxi_zb, r8 ; vshuffle	x11, x6, x7, r11
	vconv.bf16.fp32	y3, dma17 ; vmov	za[i3], y5 ; movx	i0, #28
	vshuffle	x8, x4, x5, r10
	mmac.f	dma19, dma19, mxi_x3, mxi_zb, r8 ; vshuffle	x9, x4, x5, r11
	vconv.bf16.fp32	y2, dma18 ; vmov	za[i0], y4 ; movx	i1, #29
	vshuffle	x10, x6, x7, r10
	vshuffle	x11, x6, x7, r11
	vconv.bf16.fp32	y3, dma19 ; vmov	za[i1], y5 ; movx	i2, #30
	vshuffle	x8, x4, x5, r10
	vshuffle	x9, x4, x5, r11
	vmov	za[i2], y4 ; movx	i3, #31
	vshuffle	x10, x6, x7, r10
	vshuffle	x11, x6, x7, r11
	vldb	x4, [p4, #0x0] ; vmov	za[i3], y5
	vldb	x5, [p4, #0x80]
	vldb	x6, [p4, #0x100] ; vmov	zb, za
	vldb	x7, [p4, #0x180]
	padda	[p2], m2 ; paddb	[p4], m2
	nop
	add	r22, r22, #-1
	nop
	nop
	mmac.f	dma0, dma0, x12, zb, r9
	mmac.f	dma1, dma1, x13, zb, r9
	mmac.f	dma2, dma2, x14, zb, r9
	mmac.f	dma3, dma3, x15, zb, r9 ; jnz	r22, #.Lfv_body
	mmac.f	dma4, dma4, x4, zb, r9
	mmac.f	dma5, dma5, x5, zb, r9
	mmac.f	dma6, dma6, x6, zb, r9
	mmac.f	dma7, dma7, x7, zb, r9
	movx	r9, #0x0
	nop
	nop
	nop
	nop
	nop
	vst	cmah0, [p3, #0x80]
	vst	cmal0, [p3], #0x100
	vst	cmah1, [p3, #0x80]
	vst	cmal1, [p3], #0x100
	vst	cmah2, [p3, #0x80]
	vst	cmal2, [p3], #0x100
	vst	cmah3, [p3, #0x80]
	vst	cmal3, [p3], #0x100
	vst	cmah4, [p3, #0x80]
	vst	cmal4, [p3], #0x100
	vst	cmah5, [p3, #0x80]
	vst	cmal5, [p3], #0x100
	vst	cmah6, [p3, #0x80]
	vst	cmal6, [p3], #0x100
	vst	cmah7, [p3, #0x80]
	vst	cmal7, [p3], #0x100
	ret	lr
	mov	r8, r26
	mov	r9, r27
	mov	r10, r28
	mov	r11, r29
	nop
.Lfv_tile_end:
	.size	fv_tile, .Lfv_tile_end-fv_tile
