	.text
	.section	.text.qk_half,"ax",@progbits
	.globl	qk_half
	.p2align	5
	.type	qk_half,@function
qk_half:
	mov	r26, r8
	mov	r27, r9
	movx	r8, #0x309
	movx	r9, #0x308
	movxm	m1, #8448
	movxm	m2, #1152
	mov	p5, p0
	mov	p4, p0
	mov	p3, p1
	nop
	padda	[p4], m1
	nop
	nop
	nop
	nop
	nop
	nop
	mova	r24, #0x0 ; movs	p0, p5
	movx	i0, #0
	movx	i1, #1
	vldb.fill	[p0, lf0, r24] ; movx	i2, #2
	vldb.pop	mxi_za[i0], [p0, lf0, r24] ; movs	p1, p3 ; movx	i3, #3
	vldb.pop	mxi_za[i1], [p0, lf0, r24] ; movx	i0, #4
	vldb.pop	mxi_za[i2], [p0, lf0, r24] ; movx	i1, #5
	mova	r25, #0x0 ; vldb.pop	mxi_za[i3], [p0, lf0, r24] ; movx	i2, #6
	vlda.fill	[p1, lf1, r25] ; vldb.pop	mxi_za[i0], [p0, lf0, r24] ; movx	i3, #7
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.pop	mxi_za[i1], [p0, lf0, r24] ; movx	i0, #8
	vlda.fill	[p1, lf1, r25] ; vldb.pop	mxi_za[i2], [p0, lf0, r24] ; movx	i1, #9
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.pop	mxi_za[i3], [p0, lf0, r24] ; movx	i2, #10
	vlda.fill	[p1, lf1, r25] ; vldb.pop	mxi_za[i0], [p0, lf0, r24] ; movx	i3, #11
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
	mova	r24, #0x0 ; movs	p0, p4
	movx	i0, #0
	vmov	mxi_zb, mxi_za ; movx	i1, #1
	vldb.fill	[p0, lf0, r24] ; movx	i2, #2
	vldb.pop	mxi_za[i0], [p0, lf0, r24] ; movx	i3, #3
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.pop	mxi_za[i1], [p0, lf0, r24] ; movx	i0, #4
	vlda.fill	[p1, lf1, r25] ; vldb.pop	mxi_za[i2], [p0, lf0, r24] ; movx	i1, #5
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.pop	mxi_za[i3], [p0, lf0, r24] ; movx	i2, #6
	vlda.fill	[p1, lf1, r25] ; vldb.pop	mxi_za[i0], [p0, lf0, r24] ; movx	i3, #7
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.pop	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma0, dma0, mxi_x0, mxi_zb, r8 ; movx	i0, #8
	vlda.fill	[p1, lf1, r25] ; vldb.pop	mxi_za[i2], [p0, lf0, r24] ; mmac.f	dma1, dma1, mxi_x1, mxi_zb, r8 ; movx	i1, #9
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.pop	mxi_za[i3], [p0, lf0, r24] ; mmac.f	dma2, dma2, mxi_x2, mxi_zb, r8 ; movx	i2, #10
	vlda.fill	[p1, lf1, r25] ; vldb.pop	mxi_za[i0], [p0, lf0, r24] ; mmac.f	dma3, dma3, mxi_x3, mxi_zb, r8 ; movx	i3, #11
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.pop	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma4, dma4, mxi_x0, mxi_zb, r8 ; movx	i0, #12
	vlda.fill	[p1, lf1, r25] ; vldb.pop	mxi_za[i2], [p0, lf0, r24] ; mmac.f	dma5, dma5, mxi_x1, mxi_zb, r8 ; movx	i1, #13
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.pop	mxi_za[i3], [p0, lf0, r24] ; mmac.f	dma6, dma6, mxi_x2, mxi_zb, r8 ; movx	i2, #14
	vldb.pop	mxi_za[i0], [p0, lf0, r24] ; mmac.f	dma7, dma7, mxi_x3, mxi_zb, r8 ; movx	i3, #15
	vldb.pop	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma8, dma8, mxi_x0, mxi_zb, r8 ; movx	i0, #16
	vldb.pop	mxi_za[i2], [p0, lf0, r24] ; mmac.f	dma9, dma9, mxi_x1, mxi_zb, r8 ; movx	i1, #17
	vldb.pop	mxi_za[i3], [p0, lf0, r24] ; mmac.f	dma10, dma10, mxi_x2, mxi_zb, r8 ; movs	p1, p3 ; movx	i2, #18
	vldb.pop	mxi_za[i0], [p0, lf0, r24] ; mmac.f	dma11, dma11, mxi_x3, mxi_zb, r8 ; movx	i3, #19
	vldb.pop	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma12, dma12, mxi_x0, mxi_zb, r8 ; movx	i0, #20
	padda	[p1], m2 ; vldb.pop	mxi_za[i2], [p0, lf0, r24] ; mmac.f	dma13, dma13, mxi_x1, mxi_zb, r8 ; movx	i1, #21
	vldb.pop	mxi_za[i3], [p0, lf0, r24] ; mmac.f	dma14, dma14, mxi_x2, mxi_zb, r8 ; movx	i2, #22
	vldb.pop	mxi_za[i0], [p0, lf0, r24] ; mmac.f	dma15, dma15, mxi_x3, mxi_zb, r8 ; movx	i3, #23
	mova	r25, #0x0 ; vldb.pop	mxi_za[i1], [p0, lf0, r24] ; movx	i0, #24
	vlda.fill	[p1, lf1, r25] ; vldb.pop	mxi_za[i2], [p0, lf0, r24] ; movx	i1, #25
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.pop	mxi_za[i3], [p0, lf0, r24] ; movx	i2, #26
	vlda.fill	[p1, lf1, r25] ; vldb.pop	mxi_za[i0], [p0, lf0, r24] ; movx	i3, #27
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.pop	mxi_za[i1], [p0, lf0, r24] ; movx	i0, #28
	vlda.fill	[p1, lf1, r25] ; vldb.pop	mxi_za[i2], [p0, lf0, r24] ; movx	i1, #29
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
	nop
	nop
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25]
	vlda.fill	[p1, lf1, r25]
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25]
	vlda.fill	[p1, lf1, r25]
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; mmac.f	dma0, dma0, mxi_x0, mxi_zb, r9
	vlda.fill	[p1, lf1, r25] ; mmac.f	dma1, dma1, mxi_x1, mxi_zb, r9
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; mmac.f	dma2, dma2, mxi_x2, mxi_zb, r9
	vlda.fill	[p1, lf1, r25] ; mmac.f	dma3, dma3, mxi_x3, mxi_zb, r9
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; mmac.f	dma4, dma4, mxi_x0, mxi_zb, r9
	vlda.fill	[p1, lf1, r25] ; mmac.f	dma5, dma5, mxi_x1, mxi_zb, r9
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; mmac.f	dma6, dma6, mxi_x2, mxi_zb, r9
	mmac.f	dma7, dma7, mxi_x3, mxi_zb, r9
	mmac.f	dma8, dma8, mxi_x0, mxi_zb, r9
	mmac.f	dma9, dma9, mxi_x1, mxi_zb, r9
	mmac.f	dma10, dma10, mxi_x2, mxi_zb, r9
	mmac.f	dma11, dma11, mxi_x3, mxi_zb, r9
	mmac.f	dma12, dma12, mxi_x0, mxi_zb, r9
	mmac.f	dma13, dma13, mxi_x1, mxi_zb, r9
	mmac.f	dma14, dma14, mxi_x2, mxi_zb, r9
	mmac.f	dma15, dma15, mxi_x3, mxi_zb, r9
	nop
	nop
	nop
	nop
	nop
	vst	cmah0, [p2, #0x80]
	vst	cmal0, [p2], #0x100
	vst	cmah1, [p2, #0x80]
	vst	cmal1, [p2], #0x100
	vst	cmah2, [p2, #0x80]
	vst	cmal2, [p2], #0x100
	vst	cmah3, [p2, #0x80]
	vst	cmal3, [p2], #0x100
	vst	cmah4, [p2, #0x80]
	vst	cmal4, [p2], #0x100
	vst	cmah5, [p2, #0x80]
	vst	cmal5, [p2], #0x100
	vst	cmah6, [p2, #0x80]
	vst	cmal6, [p2], #0x100
	vst	cmah7, [p2, #0x80]
	vst	cmal7, [p2], #0x100
	vst	cmah8, [p2, #0x80]
	vst	cmal8, [p2], #0x100
	vst	cmah9, [p2, #0x80]
	vst	cmal9, [p2], #0x100
	vst	cmah10, [p2, #0x80]
	vst	cmal10, [p2], #0x100
	vst	cmah11, [p2, #0x80]
	vst	cmal11, [p2], #0x100
	vst	cmah12, [p2, #0x80]
	vst	cmal12, [p2], #0x100
	vst	cmah13, [p2, #0x80]
	vst	cmal13, [p2], #0x100
	vst	cmah14, [p2, #0x80]
	vst	cmal14, [p2], #0x100
	vst	cmah15, [p2, #0x80]
	vst	cmal15, [p2], #0x100
	ret	lr
	mov	r8, r26
	mov	r9, r27
	nop
	nop
	nop
.Lqk_half_end:
	.size	qk_half, .Lqk_half_end-qk_half
