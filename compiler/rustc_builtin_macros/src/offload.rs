use rustc_ast::ast;
use rustc_ast::token::{Delimiter, IdentKind, Token, TokenKind};
use rustc_ast::tokenstream::{DelimSpan, Spacing, TokenStream, TokenTree};
use rustc_expand::base::{Annotatable, ExtCtxt};
use rustc_session::config::Offload;
use rustc_span::{DUMMY_SP, Ident, Span, sym};
use thin_vec::thin_vec;

use crate::diagnostics;

fn compile_for_device(ecx: &mut ExtCtxt<'_>) -> bool {
    ecx.sess.opts.unstable_opts.offload.iter().any(|o| matches!(o, Offload::Device(_)))
}

fn outer_normal_attr(normal: &Box<ast::NormalAttr>, id: ast::AttrId, span: Span) -> ast::Attribute {
    let style = ast::AttrStyle::Outer;
    let kind = ast::AttrKind::Normal(normal.clone());
    ast::Attribute { kind, id, style, span }
}

fn extract_fn(
    item: &Annotatable,
) -> Option<(ast::Visibility, ast::FnSig, Ident, ast::Generics, Option<Box<ast::Block>>)> {
    let fn_item_kind_and_vis = match item {
        Annotatable::Item(iitem) => Some((&iitem.kind, &iitem.vis)),
        Annotatable::Stmt(stmt) if let ast::StmtKind::Item(iitem) = &stmt.kind => {
            Some((&iitem.kind, &iitem.vis))
        }
        _ => None,
    };

    if let Some((item_kind, visibility)) = fn_item_kind_and_vis
        && let ast::ItemKind::Fn(kind) = item_kind
    {
        Some((
            visibility.clone(),
            kind.sig.clone(),
            kind.ident,
            kind.generics.clone(),
            kind.body.clone(),
        ))
    } else {
        None
    }
}

/// The `offload_kernel` macro expands the function into two separate definitions:
/// one on the host to handle the call, and one on the device for executing the kernel.
///
/// ```
/// #[offload_kernel]
/// fn foo(a: &[f32], b: &[f32], c: *mut f32) {
///     *c = a[0] + b[0];
/// }
/// ```
///
/// This expands to the host-side function:
///
/// ```
/// #[inline(never)]
/// fn foo(_: &[f32], _: &[f32], _: *mut f32) {
///     ::core::panicking::panic("not implemented")
/// }
/// ```
///
/// And the device-side kernel:
///
/// ```
/// #[rustc_offload_kernel]
/// unsafe extern "gpu-kernel" fn foo(a: &[f32], b: &[f32], c: *mut f32) {
///     *c = a[0] + b[0];
/// }
/// ```
pub(crate) fn expand_kernel(
    ecx: &mut ExtCtxt<'_>,
    expand_span: Span,
    _meta_item: &ast::MetaItem,
    item: Annotatable,
) -> Vec<Annotatable> {
    let dcx = ecx.sess.dcx();

    let Some((vis, sig, ident, generics, body)) = extract_fn(&item) else {
        dcx.emit_err(diagnostics::OffloadKernelInvalidApplication { span: item.span() });
        return vec![item];
    };

    let span = ecx.with_def_site_ctxt(expand_span);

    // device function
    //
    // The kernel takes its parameters as a single tuple, passed by value. Offload runtimes build
    // that tuple on the host (from the host item's signature, see `core::offload::kernel_of`) and
    // pass it to the driver as one argument, like SYCL does with the kernel object.
    let mut device_sig = sig.clone();
    let device_body = if device_sig.decl.inputs.is_empty() {
        body
    } else {
        let params = std::mem::take(&mut device_sig.decl.inputs);
        let args = Ident::new(sym::offload_args, span);
        let tys = params.iter().map(|p| p.ty.clone()).collect();
        let pats = params.into_iter().map(|p| *p.pat).collect();
        device_sig.decl.inputs =
            thin_vec![ecx.param(span, args.name, ecx.ty(span, ast::TyKind::Tup(tys)))];
        let unpack = ecx.stmt_local(
            Box::new(ast::Local {
                super_: None,
                pat: Box::new(ecx.pat_tuple(span, pats)),
                ty: None,
                id: ast::DUMMY_NODE_ID,
                kind: ast::LocalKind::Init(ecx.expr_ident(span, args)),
                span,
                colon_sp: None,
                attrs: ast::AttrVec::new(),
                tokens: None,
            }),
            span,
        );
        body.map(|mut b| {
            b.stmts.insert(0, unpack);
            b
        })
    };
    let mut device_fn = ecx.item_fn(device_sig, ident, generics.clone(), device_body);

    let extern_gpu_kernel = ast::Extern::from_abi(
        Some(ast::StrLit {
            symbol: sym::gpu_kernel,
            suffix: None,
            symbol_unescaped: sym::gpu_kernel,
            style: ast::StrStyle::Cooked,
            span,
        }),
        span,
    );
    device_fn.sig.header.ext = extern_gpu_kernel;
    device_fn.sig.header.safety = ast::Safety::Unsafe(span);

    // rustc_offload_kernel attr
    let rustc_offload_kernel_attr =
        Box::new(ast::NormalAttr::from_ident(Ident::with_dummy_span(sym::rustc_offload_kernel)));
    let rustc_offload_kernel = outer_normal_attr(
        &rustc_offload_kernel_attr,
        ecx.sess.psess.attr_id_generator.mk_attr_id(),
        span,
    );

    // allow(improper_ctypes_definitions, improper_gpu_kernel_arg): the parameter tuple has a Rust
    // layout on purpose; host and device agree on it.
    let allow_tokens = [sym::improper_ctypes_definitions, sym::improper_gpu_kernel_arg]
        .into_iter()
        .enumerate()
        .flat_map(|(i, lint)| {
            let comma = (i > 0).then(|| {
                TokenTree::Token(Token::new(TokenKind::Comma, span), Spacing::Alone)
            });
            comma.into_iter().chain([TokenTree::Token(
                Token::new(TokenKind::Ident(lint, IdentKind::Normal), span),
                Spacing::Alone,
            )])
        })
        .collect::<Vec<_>>();
    let allow_item = ast::AttrItem {
        unsafety: ast::Safety::Default,
        path: ast::Path::from_ident(Ident::with_dummy_span(sym::allow)),
        args: ast::AttrArgs::Delimited(ast::DelimArgs {
            dspan: DelimSpan::from_single(span),
            delim: Delimiter::Parenthesis,
            tokens: TokenStream::from_iter(allow_tokens),
        }),
        span: DUMMY_SP,
    };
    let allow_attr = outer_normal_attr(
        &Box::new(ast::NormalAttr { item: allow_item, tokens: None }),
        ecx.sess.psess.attr_id_generator.mk_attr_id(),
        span,
    );

    let device_item = {
        let mut device_item_ecx = ecx.item(
            span,
            thin_vec![rustc_offload_kernel.clone(), allow_attr],
            ast::ItemKind::Fn(device_fn),
        );
        device_item_ecx.vis = vis.clone();

        match &item {
            Annotatable::Item(_) => Annotatable::Item(device_item_ecx),
            Annotatable::Stmt(_) => Annotatable::Stmt(ecx.stmt_item(span, device_item_ecx)),
            _ => {
                unreachable!("item kind checked previously")
            }
        }
    };

    // unimplemented! body
    let macro_expr = ecx.expr_macro_call(
        span,
        ecx.macro_call(
            span,
            ecx.std_path(span, &[sym::unimplemented]),
            Delimiter::Parenthesis,
            TokenStream::default(),
        ),
    );
    let stmt = ecx.stmt_expr(macro_expr);
    let body = ecx.block(span, thin_vec![stmt]);

    // host function
    let mut host_fn = ecx.item_fn(sig, ident, generics, Some(body));

    for param in host_fn.sig.decl.inputs.iter_mut() {
        *param.pat = ecx.pat_wild(param.pat.span);
    }

    // inline(never) attr
    let ts = vec![TokenTree::Token(
        Token::new(TokenKind::Ident(sym::never, IdentKind::Normal), span),
        Spacing::Joint,
    )];

    let never_arg = ast::DelimArgs {
        dspan: DelimSpan::from_single(span),
        delim: Delimiter::Parenthesis,
        tokens: TokenStream::from_iter(ts),
    };

    let inline_item = ast::AttrItem {
        unsafety: ast::Safety::Default,
        path: ast::Path::from_ident(Ident::with_dummy_span(sym::inline)),
        args: ast::AttrArgs::Delimited(never_arg),
        span: DUMMY_SP,
    };
    let inline_never_attr = Box::new(ast::NormalAttr { item: inline_item, tokens: None });

    let new_id = ecx.sess.psess.attr_id_generator.mk_attr_id();
    let inline_never = outer_normal_attr(&inline_never_attr, new_id, span);

    let host_item = {
        let mut host_item_ecx = ecx.item(
            span,
            thin_vec![rustc_offload_kernel, inline_never],
            ast::ItemKind::Fn(host_fn),
        );
        host_item_ecx.vis = vis;

        match &item {
            Annotatable::Item(_) => Annotatable::Item(host_item_ecx),
            Annotatable::Stmt(_) => Annotatable::Stmt(ecx.stmt_item(span, host_item_ecx)),
            _ => {
                unreachable!("item kind checked previously")
            }
        }
    };

    if compile_for_device(ecx) { vec![device_item] } else { vec![host_item] }
}
