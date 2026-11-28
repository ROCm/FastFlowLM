	.text
	.section	.text.mx_leaf32,"ax",@progbits
	.globl	mx_leaf32
	.p2align	5
	.type	mx_leaf32,@function
mx_leaf32:
	mov	p3, p0
	nop
	mov	p0, p2
	nop
	mov	p2, p3
	nop
	mov	r26, r8
	mov	r27, r9
	mov	r20, r0
	mov	r21, r3
	movx	r8, #776
	movx	r9, #776
	movx	r24, #0
	movx	r25, #0
	add	r8, r8, r1
	mov	r22, m0
	movxm	m0, #2304
	nop
	nop
	nop
	nop
	vldb.fill	[p0, lf0, r24]
	nop
	nop
	movs	i0, #0
	movs	i1, #1
	movs	i2, #2
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #3
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #4
	vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #5
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #6
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #7
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24]
	vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #8
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #9
	vldb.fill	[p0, lf0, r24] ; movs	i2, #10
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #11
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #12
	vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #13
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #14
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #15
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24]
	vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #16
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #17
	vldb.fill	[p0, lf0, r24] ; movs	i2, #18
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #19
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #20
	vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #21
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #22
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #23
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24]
	vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #24
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #25
	vldb.fill	[p0, lf0, r24] ; movs	i2, #26
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #27
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #28
	vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #29
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #30
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #31
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24]
	vlda.fill	[p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24]
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24]
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24]
	nop
	nop
	movs	i0, #0
	movs	i1, #1
	movs	i2, #2 ; vmov	mxi_zb, mxi_za
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #3
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #4
	vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #5
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #6
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #7
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24]
.Lbody:
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #8 ; mmac.f	dma0, dma0, mxi_x0, mxi_zb, r8
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #9 ; mmac.f	dma1, dma1, mxi_x1, mxi_zb, r8
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; movs	i2, #10 ; mmac.f	dma2, dma2, mxi_x2, mxi_zb, r8
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #11 ; mmac.f	dma3, dma3, mxi_x3, mxi_zb, r8
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #12 ; mmac.f	dma4, dma4, mxi_x0, mxi_zb, r8
	vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #13 ; mmac.f	dma5, dma5, mxi_x1, mxi_zb, r8
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #14 ; mmac.f	dma6, dma6, mxi_x2, mxi_zb, r8
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #15 ; mmac.f	dma7, dma7, mxi_x3, mxi_zb, r8
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma8, dma8, mxi_x0, mxi_zb, r8
	vlda.fill	[p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #16 ; mmac.f	dma9, dma9, mxi_x1, mxi_zb, r8
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #17 ; mmac.f	dma10, dma10, mxi_x2, mxi_zb, r8
	vldb.fill	[p0, lf0, r24] ; movs	i2, #18 ; mmac.f	dma11, dma11, mxi_x3, mxi_zb, r8
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #19 ; mmac.f	dma12, dma12, mxi_x0, mxi_zb, r8
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #20 ; mmac.f	dma13, dma13, mxi_x1, mxi_zb, r8
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #21 ; mmac.f	dma14, dma14, mxi_x2, mxi_zb, r8
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #22 ; mmac.f	dma15, dma15, mxi_x3, mxi_zb, r8
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #23 ; mmac.f	dma16, dma16, mxi_x0, mxi_zb, r8
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma17, dma17, mxi_x1, mxi_zb, r8
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #24 ; mmac.f	dma18, dma18, mxi_x2, mxi_zb, r8
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #25 ; mmac.f	dma19, dma19, mxi_x3, mxi_zb, r8
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; movs	i2, #26 ; mmac.f	dma20, dma20, mxi_x0, mxi_zb, r8
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #27 ; mmac.f	dma21, dma21, mxi_x1, mxi_zb, r8
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #28 ; mmac.f	dma22, dma22, mxi_x2, mxi_zb, r8
	vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #29 ; mmac.f	dma23, dma23, mxi_x3, mxi_zb, r8
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #30 ; mmac.f	dma24, dma24, mxi_x0, mxi_zb, r8
	padda	[p1], m0 ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #31 ; mmac.f	dma25, dma25, mxi_x1, mxi_zb, r8
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma26, dma26, mxi_x2, mxi_zb, r8
	vlda.fill	[p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; mmac.f	dma27, dma27, mxi_x3, mxi_zb, r8
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; mmac.f	dma28, dma28, mxi_x0, mxi_zb, r8
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; mmac.f	dma29, dma29, mxi_x1, mxi_zb, r8
	mmac.f	dma30, dma30, mxi_x2, mxi_zb, r8
	mmac.f	dma31, dma31, mxi_x3, mxi_zb, r8
	movs	i0, #0 ; movx	r8, #776
	movs	i1, #1
	movs	i2, #2 ; vmov	mxi_zb, mxi_za
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #3
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #4
	vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #5
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #6
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #7
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24]
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #8 ; mmac.f	dma0, dma0, mxi_x0, mxi_zb, r9
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #9 ; mmac.f	dma1, dma1, mxi_x1, mxi_zb, r9
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; movs	i2, #10 ; mmac.f	dma2, dma2, mxi_x2, mxi_zb, r9
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #11 ; mmac.f	dma3, dma3, mxi_x3, mxi_zb, r9
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #12 ; mmac.f	dma4, dma4, mxi_x0, mxi_zb, r9
	vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #13 ; mmac.f	dma5, dma5, mxi_x1, mxi_zb, r9
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #14 ; mmac.f	dma6, dma6, mxi_x2, mxi_zb, r9
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #15 ; mmac.f	dma7, dma7, mxi_x3, mxi_zb, r9
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma8, dma8, mxi_x0, mxi_zb, r9
	vlda.fill	[p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #16 ; mmac.f	dma9, dma9, mxi_x1, mxi_zb, r9
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #17 ; mmac.f	dma10, dma10, mxi_x2, mxi_zb, r9
	vldb.fill	[p0, lf0, r24] ; movs	i2, #18 ; mmac.f	dma11, dma11, mxi_x3, mxi_zb, r9
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #19 ; mmac.f	dma12, dma12, mxi_x0, mxi_zb, r9
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #20 ; mmac.f	dma13, dma13, mxi_x1, mxi_zb, r9
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #21 ; mmac.f	dma14, dma14, mxi_x2, mxi_zb, r9
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #22 ; mmac.f	dma15, dma15, mxi_x3, mxi_zb, r9
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #23 ; mmac.f	dma16, dma16, mxi_x0, mxi_zb, r9
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma17, dma17, mxi_x1, mxi_zb, r9
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #24 ; mmac.f	dma18, dma18, mxi_x2, mxi_zb, r9
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #25 ; mmac.f	dma19, dma19, mxi_x3, mxi_zb, r9
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; movs	i2, #26 ; mmac.f	dma20, dma20, mxi_x0, mxi_zb, r9
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #27 ; mmac.f	dma21, dma21, mxi_x1, mxi_zb, r9
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #28 ; mmac.f	dma22, dma22, mxi_x2, mxi_zb, r9
	vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #29 ; mmac.f	dma23, dma23, mxi_x3, mxi_zb, r9
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #30 ; mmac.f	dma24, dma24, mxi_x0, mxi_zb, r9
	padda	[p1], m0 ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #31 ; mmac.f	dma25, dma25, mxi_x1, mxi_zb, r9
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma26, dma26, mxi_x2, mxi_zb, r9
	vlda.fill	[p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; mmac.f	dma27, dma27, mxi_x3, mxi_zb, r9
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; mmac.f	dma28, dma28, mxi_x0, mxi_zb, r9
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; mmac.f	dma29, dma29, mxi_x1, mxi_zb, r9
	mmac.f	dma30, dma30, mxi_x2, mxi_zb, r9
	mmac.f	dma31, dma31, mxi_x3, mxi_zb, r9
	movs	i0, #0
	movs	i1, #1
	movs	i2, #2 ; vmov	mxi_zb, mxi_za
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #3
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #4
	vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #5
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #6
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #7
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24]
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #8 ; mmac.f	dma0, dma0, mxi_x0, mxi_zb, r9
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #9 ; mmac.f	dma1, dma1, mxi_x1, mxi_zb, r9
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; movs	i2, #10 ; mmac.f	dma2, dma2, mxi_x2, mxi_zb, r9
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #11 ; mmac.f	dma3, dma3, mxi_x3, mxi_zb, r9
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #12 ; mmac.f	dma4, dma4, mxi_x0, mxi_zb, r9
	vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #13 ; mmac.f	dma5, dma5, mxi_x1, mxi_zb, r9
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #14 ; mmac.f	dma6, dma6, mxi_x2, mxi_zb, r9
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #15 ; mmac.f	dma7, dma7, mxi_x3, mxi_zb, r9
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma8, dma8, mxi_x0, mxi_zb, r9
	vlda.fill	[p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #16 ; mmac.f	dma9, dma9, mxi_x1, mxi_zb, r9
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #17 ; mmac.f	dma10, dma10, mxi_x2, mxi_zb, r9
	vldb.fill	[p0, lf0, r24] ; movs	i2, #18 ; mmac.f	dma11, dma11, mxi_x3, mxi_zb, r9
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #19 ; mmac.f	dma12, dma12, mxi_x0, mxi_zb, r9
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #20 ; mmac.f	dma13, dma13, mxi_x1, mxi_zb, r9
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #21 ; mmac.f	dma14, dma14, mxi_x2, mxi_zb, r9
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #22 ; mmac.f	dma15, dma15, mxi_x3, mxi_zb, r9
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #23 ; mmac.f	dma16, dma16, mxi_x0, mxi_zb, r9
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma17, dma17, mxi_x1, mxi_zb, r9
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #24 ; mmac.f	dma18, dma18, mxi_x2, mxi_zb, r9
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #25 ; mmac.f	dma19, dma19, mxi_x3, mxi_zb, r9
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; movs	i2, #26 ; mmac.f	dma20, dma20, mxi_x0, mxi_zb, r9
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #27 ; mmac.f	dma21, dma21, mxi_x1, mxi_zb, r9
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #28 ; mmac.f	dma22, dma22, mxi_x2, mxi_zb, r9
	vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #29 ; mmac.f	dma23, dma23, mxi_x3, mxi_zb, r9
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #30 ; mmac.f	dma24, dma24, mxi_x0, mxi_zb, r9
	padda	[p1], m0 ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #31 ; mmac.f	dma25, dma25, mxi_x1, mxi_zb, r9
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma26, dma26, mxi_x2, mxi_zb, r9
	vlda.fill	[p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; mmac.f	dma27, dma27, mxi_x3, mxi_zb, r9
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; mmac.f	dma28, dma28, mxi_x0, mxi_zb, r9
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; mmac.f	dma29, dma29, mxi_x1, mxi_zb, r9
	mmac.f	dma30, dma30, mxi_x2, mxi_zb, r9
	mmac.f	dma31, dma31, mxi_x3, mxi_zb, r9
	movs	i0, #0
	movs	i1, #1
	movs	i2, #2 ; vmov	mxi_zb, mxi_za
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #3
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #4
	vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #5
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #6
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #7
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24]
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #8 ; mmac.f	dma0, dma0, mxi_x0, mxi_zb, r9
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #9 ; mmac.f	dma1, dma1, mxi_x1, mxi_zb, r9
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; movs	i2, #10 ; mmac.f	dma2, dma2, mxi_x2, mxi_zb, r9
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #11 ; mmac.f	dma3, dma3, mxi_x3, mxi_zb, r9
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #12 ; mmac.f	dma4, dma4, mxi_x0, mxi_zb, r9
	vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #13 ; mmac.f	dma5, dma5, mxi_x1, mxi_zb, r9
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #14 ; mmac.f	dma6, dma6, mxi_x2, mxi_zb, r9
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #15 ; mmac.f	dma7, dma7, mxi_x3, mxi_zb, r9
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma8, dma8, mxi_x0, mxi_zb, r9
	vlda.fill	[p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #16 ; mmac.f	dma9, dma9, mxi_x1, mxi_zb, r9
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #17 ; mmac.f	dma10, dma10, mxi_x2, mxi_zb, r9
	vldb.fill	[p0, lf0, r24] ; movs	i2, #18 ; mmac.f	dma11, dma11, mxi_x3, mxi_zb, r9
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #19 ; mmac.f	dma12, dma12, mxi_x0, mxi_zb, r9
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #20 ; mmac.f	dma13, dma13, mxi_x1, mxi_zb, r9
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #21 ; mmac.f	dma14, dma14, mxi_x2, mxi_zb, r9
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #22 ; mmac.f	dma15, dma15, mxi_x3, mxi_zb, r9
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #23 ; mmac.f	dma16, dma16, mxi_x0, mxi_zb, r9
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma17, dma17, mxi_x1, mxi_zb, r9
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #24 ; mmac.f	dma18, dma18, mxi_x2, mxi_zb, r9
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #25 ; mmac.f	dma19, dma19, mxi_x3, mxi_zb, r9
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; movs	i2, #26 ; mmac.f	dma20, dma20, mxi_x0, mxi_zb, r9
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #27 ; mmac.f	dma21, dma21, mxi_x1, mxi_zb, r9
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #28 ; mmac.f	dma22, dma22, mxi_x2, mxi_zb, r9
	vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #29 ; mmac.f	dma23, dma23, mxi_x3, mxi_zb, r9
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #30 ; mmac.f	dma24, dma24, mxi_x0, mxi_zb, r9
	padda	[p1], m0 ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #31 ; mmac.f	dma25, dma25, mxi_x1, mxi_zb, r9
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma26, dma26, mxi_x2, mxi_zb, r9
	vlda.fill	[p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; mmac.f	dma27, dma27, mxi_x3, mxi_zb, r9
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; mmac.f	dma28, dma28, mxi_x0, mxi_zb, r9
	vlda.pop.ebs8	mxi_y1, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; mmac.f	dma29, dma29, mxi_x1, mxi_zb, r9 ; add	r20, r20, #-1
	mmac.f	dma30, dma30, mxi_x2, mxi_zb, r9
	movs	i3, #3 ; mmac.f	dma31, dma31, mxi_x3, mxi_zb, r9
	movs	i0, #0
	movs	i1, #1
	movs	i2, #2 ; vmov	mxi_zb, mxi_za
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; jnz	r20, #.Lbody
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #4
	vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #5
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #6
	vlda.pop.ebs8	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #7
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24]
	nop
	nop
	jz	r21, #.Lnostore
	nop
	nop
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
	vst	cmah16, [p2, #0x80]
	vst	cmal16, [p2], #0x100
	vst	cmah17, [p2, #0x80]
	vst	cmal17, [p2], #0x100
	vst	cmah18, [p2, #0x80]
	vst	cmal18, [p2], #0x100
	vst	cmah19, [p2, #0x80]
	vst	cmal19, [p2], #0x100
	vst	cmah20, [p2, #0x80]
	vst	cmal20, [p2], #0x100
	vst	cmah21, [p2, #0x80]
	vst	cmal21, [p2], #0x100
	vst	cmah22, [p2, #0x80]
	vst	cmal22, [p2], #0x100
	vst	cmah23, [p2, #0x80]
	vst	cmal23, [p2], #0x100
	vst	cmah24, [p2, #0x80]
	vst	cmal24, [p2], #0x100
	vst	cmah25, [p2, #0x80]
	vst	cmal25, [p2], #0x100
	vst	cmah26, [p2, #0x80]
	vst	cmal26, [p2], #0x100
	vst	cmah27, [p2, #0x80]
	vst	cmal27, [p2], #0x100
	vst	cmah28, [p2, #0x80]
	vst	cmal28, [p2], #0x100
	vst	cmah29, [p2, #0x80]
	vst	cmal29, [p2], #0x100
	vst	cmah30, [p2, #0x80]
	vst	cmal30, [p2], #0x100
	vst	cmah31, [p2, #0x80]
	vst	cmal31, [p2], #0x100
.Lnostore:
	nop
	ret	lr
	nop
	nop
	mov	m0, r22
	mov	r8, r26
	mov	r9, r27
.Lmx_leaf32_end:
	.size	mx_leaf32, .Lmx_leaf32_end-mx_leaf32
