	.text
	.section	.text.qk_half,"ax",@progbits
	.globl	qk_half
	.p2align	5
	.type	qk_half,@function
qk_half:
	mov	r26, r8
	mov	r27, r9
	mov	r28, r10
	mov	r29, r11
	mov	r30, r12
	movx	r8, #0x309
	movx	r9, #0x308
	movx	r10, #0x18
	movx	r11, #0x19
	movx	r12, #0x0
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
	nop
	vmov	y0, cmal0
	vmov	y1, cmah0
	vmov	y2, cmal1
	vmov	y3, cmah1
	vshuffle	x8, x0, x1, r10
	vshuffle	x9, x2, x3, r10
	vshuffle	x10, x4, x5, r11
	vshuffle	x11, x6, x7, r11
	vmov	y0, cmal2
	vmov	y1, cmah2
	vadd.f	y4, y4, y5, r12 ; vmov	y2, cmal3
	vmov	y3, cmah3
	vshuffle	x12, x0, x1, r10
	vshuffle	x13, x2, x3, r10
	vshuffle	x14, x4, x5, r11
	vst	y4, [p2], #0x100 ; vshuffle	x15, x6, x7, r11
	vmov	y0, cmal4
	vmov	y1, cmah4
	vadd.f	y6, y6, y7, r12 ; vmov	y2, cmal5
	vmov	y3, cmah5
	vshuffle	x8, x0, x1, r10
	vshuffle	x9, x2, x3, r10
	vshuffle	x10, x4, x5, r11
	vst	y6, [p2], #0x100 ; vshuffle	x11, x6, x7, r11
	vmov	y0, cmal6
	vmov	y1, cmah6
	vadd.f	y4, y4, y5, r12 ; vmov	y2, cmal7
	vmov	y3, cmah7
	vshuffle	x12, x0, x1, r10
	vshuffle	x13, x2, x3, r10
	vshuffle	x14, x4, x5, r11
	vst	y4, [p2], #0x100 ; vshuffle	x15, x6, x7, r11
	vmov	y0, cmal8
	vmov	y1, cmah8
	vadd.f	y6, y6, y7, r12 ; vmov	y2, cmal9
	vmov	y3, cmah9
	vshuffle	x8, x0, x1, r10
	vshuffle	x9, x2, x3, r10
	vshuffle	x10, x4, x5, r11
	vst	y6, [p2], #0x100 ; vshuffle	x11, x6, x7, r11
	vmov	y0, cmal10
	vmov	y1, cmah10
	vadd.f	y4, y4, y5, r12 ; vmov	y2, cmal11
	vmov	y3, cmah11
	vshuffle	x12, x0, x1, r10
	vshuffle	x13, x2, x3, r10
	vshuffle	x14, x4, x5, r11
	vst	y4, [p2], #0x100 ; vshuffle	x15, x6, x7, r11
	vmov	y0, cmal12
	vmov	y1, cmah12
	vadd.f	y6, y6, y7, r12 ; vmov	y2, cmal13
	vmov	y3, cmah13
	vshuffle	x8, x0, x1, r10
	vshuffle	x9, x2, x3, r10
	vshuffle	x10, x4, x5, r11
	vst	y6, [p2], #0x100 ; vshuffle	x11, x6, x7, r11
	vmov	y0, cmal14
	vmov	y1, cmah14
	vadd.f	y4, y4, y5, r12 ; vmov	y2, cmal15
	vmov	y3, cmah15
	vshuffle	x12, x0, x1, r10
	vshuffle	x13, x2, x3, r10
	vshuffle	x14, x4, x5, r11
	vst	y4, [p2], #0x100 ; vshuffle	x15, x6, x7, r11
	nop
	nop
	vadd.f	y6, y6, y7, r12
	nop
	nop
	nop
	nop
	vst	y6, [p2], #0x100
	nop
	ret	lr
	mov	r8, r26
	mov	r9, r27
	mov	r10, r28
	mov	r11, r29
	mov	r12, r30
.Lqk_half_end:
	.size	qk_half, .Lqk_half_end-qk_half
	.section	.stack_sizes,"o",@progbits,.text.qk_half
	.long	qk_half
	.byte	0
